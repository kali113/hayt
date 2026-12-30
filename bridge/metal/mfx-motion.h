// SPDX-License-Identifier: GPL-3.0-or-later
// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// `HAYT_METALFX_MOTION_SHARP`: MetalFX's picture is nearly as sharp while it moves as when it stands still.
//
// MetalFX's temporal scaler gathers a picture over time. What moves is fetched from between the points of the last picture, so
// it is mixed anew every time and gets soft; what stands still is not. The author measured, against FSR 4 on the same walk: as
// much fine detail where nothing moves, a fifth to a quarter less where something does, nearly all of that from 0.3 points of
// the screen per frame on. So the pass that brings MetalFX's picture into the title's texture sharpens what moves, by the motion
// the scaler got, and leaves alone what stands, and what has no past to be fetched: rims, hair, leaves, wires. It goes by the
// light of a point, never lighter or darker than the points next to it, and one number for all three colors, so coloured lamps
// do not flare. With HAYT_METALFX_RIM it is that pass (mfx-calm.h), which also takes it back where it smooths an outline, softens
// moving light or calms what has just come free; without it, the kernels here. Never behind FSR 4 or the spatial scaler.
// Cost, the author's figures, none measured here: 0.2 to 0.35 ms on Apple family 9 and 10 (M4 Pro, M5 Pro), 0.5 to 0.8 ms on
// family 7 (M1). HardwarePolicy sets `auto` on families 9 and 10. tools/tests/mfx-motion.sh runs it on made-up pictures.
//
// `auto`: only behind the kind of scaler it was measured with (below). A number from 0.1 to 1 is the most a moving point gets,
// behind any kind; `0` or unset is off.

// macOS has more than one kind of MetalFX's temporal scaler and picks by chip, GPU cores and picture size; the class name tells.
// V4: M1 to M4, M5 with fewer than 20 GPU cores, and with 20 above 4,096,000 points. BBR, another network: M5 with more cores.
// All the author measured was with V4; how soft the others get in motion nobody has seen, and an unknown one counts as such.
static int mfx_kind_tried(const char *kind)
{
    const size_t n = kind ? strlen(kind) : 0;
    return n >= 2 && !strcmp(kind + n - 2, "V4");
}

// What decides, shared by the kernels here and mfx-calm.h's finish. `all` is the sum of the squares of the four ways around a
// point in points of the screen per frame, `apart` how far they differ along one side. None up to 0.03 points a frame, all from
// 0.3 on. Where the four go different ways lies a rim, hair, leaves or a wire: all while they differ by a twentieth of their way,
// none from a quarter on. No number, or more than half the width: the title does not know, which counts as standing still.
// `mfx_gain`: by what a point is multiplied, from its light (times the exposure, so it lies around one) and that of the four
// next to it. Black, and beside a light without an end or one that is no number, everything stays what it is.
#define MFX_MOTION_LINES \
    "struct MotionArgs { uint2 size; float2 step; float2 scale; float base; float most; float exposure; };\n" \
    "static inline float mfx_share(float all, float apart, float reach) {\n" \
    "    if (!(all < reach * reach)) return 0.0f;\n" \
    "    const float went = sqrt(all) * 0.5f, x = fmin(fmax((went - 0.03f) / 0.27f, 0.0f), 1.0f);\n" \
    "    const float y = fmin(fmax(1.25f - 5.0f * apart / (went + 0.3f), 0.0f), 1.0f);\n" \
    "    return x * x * (3.0f - 2.0f * x) * (y * y * (3.0f - 2.0f * y)); }\n" \
    "static inline float mfx_gain(float c, float n, float s, float w, float e, float much) {\n" \
    "    if (!(c > 0.0f) || !(c + fabs(n) + fabs(s) + fabs(w) + fabs(e) < 1e30f)) return 1.0f;\n" \
    "    n = fmax(n, 0.0f); s = fmax(s, 0.0f); w = fmax(w, 0.0f); e = fmax(e, 0.0f);\n" \
    "    const float tc = c / (1.0f + c), tn = n / (1.0f + n), ts = s / (1.0f + s), tw = w / (1.0f + w), te = e / (1.0f + e);\n" \
    "    const float low = fmin(tc, fmin(fmin(tn, ts), fmin(tw, te))), high = fmax(tc, fmax(fmax(tn, ts), fmax(tw, te)));\n" \
    "    const float by = sqrt(fmin(low, 1.0f - high) / high) * -0.125f * much;\n" \
    "    const float t = fmin(fmax((tc + (tn + ts + tw + te) * by) / (1.0f + 4.0f * by), low), high);\n" \
    "    return t / ((1.0f - t) * c); }\n" \
    /* The four points of the motion texture around this one, never beside the part of it in use. */ \
    "static inline float mfx_wanted(texture2d<float, access::sample> motion, uint2 p, constant MotionArgs &a) {\n" \
    "    if (a.most <= a.base) return a.base;\n" \
    "    constexpr sampler four(coord::pixel, address::clamp_to_edge, filter::nearest);\n" \
    "    const float2 at = clamp((float2(p) + 0.5f) * a.step, float2(1.0f), float2(a.size) * a.step - 1.0f);\n" \
    "    const float4 x = motion.gather(four, at, int2(0), component::x) * a.scale.x, y = motion.gather(four, at, int2(0), component::y) * a.scale.y;\n" \
    "    const float4 way = x * x + y * y;\n" \
    "    const float across = max(max(x.x, x.y), max(x.z, x.w)) - min(min(x.x, x.y), min(x.z, x.w)), down = max(max(y.x, y.y), max(y.z, y.w)) - min(min(y.x, y.y), min(y.z, y.w));\n" \
    "    return max(a.base, a.most * mfx_share(way.x + way.y + way.z + way.w, max(across, down), float(a.size.x))); }\n" \
    "static inline float mfx_light(float3 v, constant MotionArgs &a) { return dot(v, float3(0.2126f, 0.7152f, 0.0722f)) * a.exposure; }\n"

static const char *MFX_MOTION_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    MFX_MOTION_LINES
    "typedef texture2d<float, access::read> Picture;\n"
    // The brightest a half can hold is the most: a strong color may lie above the light it is measured by.
    "static float4 finished(Picture from, texture2d<float, access::sample> motion, uint2 p, constant MotionArgs &a) {\n"
    "    const float4 own = from.read(p);\n"
    "    const float much = mfx_wanted(motion, p, a);\n"
    "    if (much <= 0.001f) return own;\n"
    "    const uint2 last = a.size - 1u;\n"
    "    const float n = mfx_light(from.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb, a), s = mfx_light(from.read(uint2(p.x, min(p.y + 1u, last.y))).rgb, a);\n"
    "    const float w = mfx_light(from.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb, a), e = mfx_light(from.read(uint2(min(p.x + 1u, last.x), p.y)).rgb, a);\n"
    "    const float gain = mfx_gain(mfx_light(own.rgb, a), n, s, w, e, much);\n"
    "    return gain == 1.0f ? own : float4(min(own.rgb * gain, float3(65504.0f)), own.a); }\n"
    "static uint pack9(float3 v) {\n"
    "    const float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
    "    const float m = max(c.r, max(c.g, c.b)); int e = max(-16, m > 0.0f ? int(floor(log2(m))) : -16) + 16;\n"
    "    float d = exp2(float(e - 24));\n"
    "    if (int(floor(m / d + 0.5f)) == 512) { d *= 2.0f; e++; }\n"
    "    const uint3 q = min(uint3(511u), uint3(floor(c / d + 0.5f)));\n"
    "    return q.r | (q.g << 9u) | (q.b << 18u) | (uint(clamp(e, 0, 31)) << 27u); }\n"
    "kernel void mfx_motion(Picture from [[texture(0)]], texture2d<float, access::write> to [[texture(1)]], texture2d<float, access::sample> motion [[texture(2)]],\n"
    "                       constant MotionArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (all(p < a.size)) to.write(finished(from, motion, p, a), p); }\n"
    "kernel void mfx_motion_rgb9e5(Picture from [[texture(0)]], texture2d<uint, access::write> to [[texture(1)]], texture2d<float, access::sample> motion [[texture(2)]],\n"
    "                              constant MotionArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (all(p < a.size)) to.write(uint4(pack9(finished(from, motion, p, a).rgb), 0u, 0u, 0u), p); }\n";

// The size of the output; from its points to those of the motion texture; from the motion's numbers to points of the output; the
// sharpening everywhere and that of what moves; the exposure by which the light comes to lie around one.
struct mfx_motion_args { uint32_t w, h; float step_x, step_y, scale_x, scale_y, base, most, exposure, none; };

// The relaxed math rules keep the questions for numbers that are none, which the fast ones drop, in a far shorter program than
// the safe ones (the author's: 1500 bytes of GPU code against 9000).
static MTLCompileOptions *mfx_motion_options(void)
{
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeRelaxed;
    return o;
}

// The switch: below 0 is `auto`, 0 off, else the most a moving point gets. What cannot be read is off.
static float mfx_motion_asked(const char *e)
{
    char *end;
    if (e && !strcmp(e, "auto")) return -1.0f;
    const float v = e && *e ? strtof(e, &end) : 0.0f;
    if (!e || !*e || *end || !(v > 0.0f)) return 0.0f;
    return v > 1.0f ? 1.0f : v;
}

static float mfx_motion_setting(void)
{
    static float asked;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ asked = mfx_motion_asked(getenv("HAYT_METALFX_MOTION_SHARP")); });
    return asked;
}

// What the pass is told; 0: this frame goes the way it went without it. `most`: of a moving point, behind this scaler. `own`:
// HAYT_METALFX_SHARPNESS, below 0 where not set; only its 0 is none at all. `base`: the sharpening everywhere; the larger counts
// at every point. Where the motion tells nothing only `base` is left: when the scaler begins without a past (`anew`), as behind a
// cut, and where the motion holds the jitter, so nothing ever stands still. `flags` are the upscale's (2: motion at output size,
// 4: jittered motion). `scale`: what the scaler is told makes points of the render size out of the motion's numbers.
static int mfx_motion_fit(struct mfx_motion_args *a, float most, float own, float base, uint64_t flags, int anew, float exposure,
                          uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, uint64_t have_w, uint64_t have_h, float scale_x, float scale_y)
{
    const int at_output_size = (flags & 0x2ull) != 0, shifted = (flags & 0x4ull) != 0;
    if ((own >= 0.0f && own <= 0.001f) || !in_w || !in_h || !out_w || !out_h || !(exposure > 0.0f) || !isfinite(exposure)) return 0;
    if (anew || shifted || most < base || !isfinite(scale_x) || !isfinite(scale_y)) most = base;
    if (most <= 0.001f) return 0;
    const uint32_t w = at_output_size ? out_w : in_w, h = at_output_size ? out_h : in_h;
    *a = (struct mfx_motion_args){ out_w, out_h, (float)w / (float)out_w, (float)h / (float)out_h,
                                   scale_x * (float)out_w / (float)in_w, scale_y * (float)out_h / (float)in_h, base, most, exposure, 0 };
    return w > 1 && h > 1 && have_w >= w && have_h >= h;
}

// 0: into a float texture; 1: into the title's (RGB9E5 packed in R32Uint).
static id<MTLComputePipelineState> mfx_motion_pipeline(int i)
{
    static id<MTLComputePipelineState> pso[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(MFX_MOTION_SOURCE) options:mfx_motion_options() error:&e];
        for (int k = 0; k < 2; k++) {
            id<MTLFunction> f = [lib newFunctionWithName:k ? @"mfx_motion_rgb9e5" : @"mfx_motion"];
            if (f) pso[k] = [device newComputePipelineStateWithFunction:f error:&e];
            if (!pso[k]) fprintf(stderr, "hayt_metal: HAYT_METALFX_MOTION_SHARP: no kernel (%s), what moves is not sharpened\n", e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pso[i];
}

// Whether this frame of the temporal scaler `scaler` is sharpened by the pass, and with what. `exposed`: the title leaves the
// exposure to the scaler or gives one, so its light is the scene's, far above one by day; 0.05 fits that (the author's figure),
// else 1. Only for this pass: what MetalFX is told is not touched.
static int mfx_motion_on(struct mfx_motion_args *a, id scaler, id<MTLTexture> motion, float own, float base, uint64_t flags, int anew, int exposed,
                         float pre_exposure, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, float scale_x, float scale_y)
{
    float most = mfx_motion_setting();
    if (most < 0.0f) {
        const char *kind = scaler ? object_getClassName(scaler) : "?";
        most = mfx_kind_tried(kind) ? 1.0f : 0.0f;
        static int said;
        if (most <= 0.0f && !said++)
            fprintf(stderr, "hayt_metal: HAYT_METALFX_MOTION_SHARP=auto: off, nobody has measured how soft this scaler (%s) gets in motion; a number from 0.1 to 1 switches it on\n", kind);
    }
    const float exposure = (exposed ? 0.05f : 1.0f) / (isfinite(pre_exposure) && pre_exposure > 0.0f ? pre_exposure : 1.0f);
    if (most <= 0.0f || !motion || motion.textureType != MTLTextureType2D || !(motion.usage & MTLTextureUsageShaderRead)
        || !mfx_motion_fit(a, most, own, base, flags, anew, exposure, in_w, in_h, out_w, out_h, motion.width, motion.height, scale_x, scale_y)
        || !mfx_motion_pipeline(0) || !mfx_motion_pipeline(1)) return 0;
    static int said_on;
    if (!anew && !said_on++)
        fprintf(stderr, "hayt_metal: HAYT_METALFX_MOTION_SHARP: what moves is sharpened by up to %.2f, the rest by %.2f (%ux%u -> %ux%u)\n",
                (double)a->most, (double)a->base, in_w, in_h, out_w, out_h);
    return 1;
}
