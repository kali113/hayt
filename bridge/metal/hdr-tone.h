// HDR10 highlights rolled off into what the screen shows now (the title's HDR10 plane, hdr.h), by the curve of ITU-R
// BT.2390. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// The title draws its picture up to the peak it was told, and at least 1000 nits (its curve's end until its own
// sliders change), while what the screen shows over SDR white moves with its brightness and the battery. With less room
// than the picture has, the light over a knee is brought into it: below the knee nothing changes, to the last bit, and
// one factor goes to the three channels, so no hue turns. With room for all of it, or HDR off, the present pipelines of
// hdr.h are used as they are.
//
// This is the only roll-off: the layer is given no CAEDRMetadata (hdr_tag_layer), so macOS does none, and clips what is
// over the screen's headroom. Its own HDR10 tone mapping (CAEDRMetadata) is not used, because its curve cannot be read
// or tested, it would not leave the picture below a knee as it is, and two in a row would dim the picture.
// Applies on every Apple family. Not measured or played by Hayt.
// Included once, after hdr.h and display-watch.h.

#include <stdatomic.h>

// The brightest the title draws before its own sliders move, in nits.
#define HDR_TITLE_PEAK 1000.0

// As `struct HdrTone` in HDR_TONE_SOURCE. `under`: PQ codes up to here are as the title drew them. `whole`: the PQ code of
// the picture's brightest; `top` and `knee` are over `whole`; `peak`: the screen's brightest, 1.0 at 10000 nits.
struct hdr_tone { float under, whole, top, knee, peak; };

static double hdr_tone_pq(double y)
{
    double p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}

// The numbers for a screen that shows `headroom` times SDR white and a picture up to `source` nits. 0: nothing to do
// (the screen has room for all of it, or the headroom is not known).
static int hdr_tone_numbers(double headroom, double source, struct hdr_tone *t)
{
    if (!(headroom >= 1.0) || !(source > 0.0)) return 0;
    double peak = headroom * HDR_REFERENCE_WHITE;
    source = fmin(source, 10000.0);
    if (peak >= source) return 0;
    double whole = hdr_tone_pq(source / 10000.0), top = hdr_tone_pq(peak / 10000.0) / whole;
    double knee = fmax(1.5 * top - 0.5, 0.0);
    t->under = (float)(knee * whole);
    t->whole = (float)whole;
    t->top = (float)top;
    t->knee = (float)knee;
    t->peak = (float)(peak / 10000.0);
    return 1;
}

// The headroom goes toward what the screen says, so a change of the screen's brightness does not show as a step: down in
// about a quarter of a second (what is over it is clipped meanwhile), up in about one. `from` under 1: nothing known yet.
static double hdr_tone_ease(double from, double to, double seconds)
{
    if (!(from >= 1.0) || !(to >= 1.0)) return to;
    double next = from + (to - from) * (1.0 - exp(-seconds / (to < from ? 0.25 : 1.0)));
    return fabs(next - to) < 0.002 * to ? to : next;
}

// The window's screen's headroom now, eased. AppKit is asked on the main thread, at most four times a second and never
// waited for; 0 until it has answered. Called by the presenting thread.
static double hdr_tone_headroom(void)
{
    static _Atomic float said;
    static _Atomic int asking;
    static uint64_t asked, last;
    static double eased;
    uint64_t now = now_ns();
    if ((!asked || now - asked > 250000000ull) && !atomic_exchange(&asking, 1)) {
        asked = now;
        dispatch_async(dispatch_get_main_queue(), ^{
            NSWindow *w = disp_window_for_layer_main();
            NSScreen *s = w.screen ?: NSScreen.mainScreen;
            if (s) atomic_store(&said, (float)s.maximumExtendedDynamicRangeColorComponentValue);
            atomic_store(&asking, 0);
        });
    }
    eased = hdr_tone_ease(eased, atomic_load(&said), last ? (double)(now - last) * 1e-9 : 0.0);
    last = now;
    return eased;
}

// The picture's brightest: what the title was told (hdr.rs: `HAYT_HDR_MAX_NITS`, else the screen's), 1000 at least.
static double hdr_tone_source(void)
{
    static double nits;
    if (nits == 0.0) {
        const char *e = getenv("HAYT_HDR_MAX_NITS");
        double asked = e ? strtod(e, NULL) : 0.0;
        double told = asked > 0.0 && isfinite(asked) ? fmin(fmax(asked, 200.0), 10000.0) : hdr_headroom() * HDR_REFERENCE_WHITE;
        nits = fmax(told, HDR_TITLE_PEAK);
    }
    return nits;
}

// The constants of the frames in flight: a slot a present.
#define HDR_TONE_RING 16
#define HDR_TONE_STRIDE 256
static id<MTLBuffer> hdr_tone_buffer;
static unsigned hdr_tone_slot;

static NSUInteger hdr_tone_offset(void)
{
    return (NSUInteger)hdr_tone_slot * HDR_TONE_STRIDE;
}

// Once a present of the title's HDR10 plane: whether it needs the roll-off, and if so its numbers in the next slot.
static int hdr_tone_next(double headroom, double source)
{
    struct hdr_tone t;
    if (!hdr_tone_numbers(headroom, source, &t)) return 0;
    if (!hdr_tone_buffer) {
        hdr_tone_buffer = [device newBufferWithLength:HDR_TONE_RING * HDR_TONE_STRIDE
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!hdr_tone_buffer) return 0;
        make_resident(hdr_tone_buffer);
    }
    hdr_tone_slot = (hdr_tone_slot + 1) % HDR_TONE_RING;
    memcpy((char *)hdr_tone_buffer.contents + hdr_tone_offset(), &t, sizeof t);
    // For the log: at the start and at each change of the headroom by a quarter, 20 lines at most.
    static double said;
    static int lines;
    if (lines < 20 && fabs(headroom - said) > 0.25 * said) {
        lines++;
        said = headroom;
        fprintf(stderr, "hayt_metal: HAYT_HDR: screen headroom %.2fx now: highlights over %.0f nits rolled off, %.0f to %.0f nits\n",
                headroom, 10000.0 * pow(fmax(pow(t.under, 1.0 / 78.84375) - 0.8359375, 0.0)
                                        / (18.8515625 - 18.6875 * pow(t.under, 1.0 / 78.84375)), 1.0 / 0.1593017578125),
                source, headroom * HDR_REFERENCE_WHITE);
    }
    return 1;
}

// For the Metal 3 presenter's encoders, after their pipeline: harmless where the pipeline takes no constants.
static void hdr_tone_bind(id<MTLRenderCommandEncoder> encoder)
{
    if (hdr_tone_buffer) [encoder setFragmentBuffer:hdr_tone_buffer offset:hdr_tone_offset() atIndex:3];
}

// Appended to PRESENT_SOURCE, after OUT_COLOUR_SOURCE with HDR_OUT 0, whose hdr_pow and hdr_pq and out_colour it uses.
static NSString *const HDR_TONE_SOURCE = @
    "struct HdrTone { float under, whole, top, knee, peak; };\n"
    // Light of a PQ code, 1.0 at 10000 nits.
    "static float3 hdr_tone_light(float3 c) {\n"
    "    float3 p = pow(saturate(c), 1.0 / 78.84375);\n"
    "    return hdr_pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);\n"
    "}\n"
    "static float3 hdr_toned(float3 c, constant HdrTone &t) {\n"
    "    float code = max(c.r, max(c.g, c.b));\n"
    "    if (code <= t.under) return out_colour(c);\n"
    // The brightest channel by the knee curve: its value and slope at the knee, flat at the picture's brightest.
    "    float e = min(code / t.whole, 1.0);\n"
    "    float s = (e - t.knee) / (1.0 - t.knee), s2 = s * s, s3 = s2 * s;\n"
    "    float to = (2.0 * s3 - 3.0 * s2 + 1.0) * t.knee + (s3 - 2.0 * s2 + s) * (1.0 - t.knee) + (3.0 * s2 - 2.0 * s3) * t.top;\n"
    "    float3 y = hdr_tone_light(c);\n"
    "    float most = max(y.r, max(y.g, y.b));\n"
    "    float now = min(hdr_tone_light(float3(to * t.whole)).r, t.peak);\n"
    "    return hdr_pq(y * (now / max(most, 1e-9)));\n"
    "}\n"
    "fragment float4 tone_present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]],\n"
    "                                      constant HdrTone &t [[buffer(3)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(hdr_toned(plane.read(at).rgb, t), 1);\n"
    "}\n"
    "fragment float4 tone_present_linear_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]],\n"
    "                                             constant HdrTone &t [[buffer(3)]]) {\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    return float4(hdr_toned(plane.sample(s, v.uv).rgb, t), 1);\n"
    "}\n";
