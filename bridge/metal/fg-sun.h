// The car's shadow in made frames, from the title's own mask of the sun's shadow (crates/hayt-gpu/src/sun_mask.rs).
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE). Included by bridge-submit.h before mtl4-fx.h.
//
// The car keeps its place in the picture and its shadow with it, while the road under the shadow moves. A made frame
// reads both real pictures along the road's motion, so at the shadow's edge one of the two comes from the shade and the
// other from the sun: the shadow is torn or doubled there. The title's mask of each frame says which of the two is right.
// The pass runs over the made picture, after whatever made it (MetalFX, or the settle step), and writes only where the
// masks are sure; without a mask of both frames it does nothing and the picture is as made. Real frames are not touched.
#pragma once
#include <stdlib.h>

#define FG_SUN_KEEP 11ull // K_CLEAR_UAV's mode that keeps a copy of the texture in place of clearing it
enum { FG_SUN_RING = 3 };  // one written by the frame being recorded, two read by the one being made

static id<MTLTexture> fg_sun_ring[FG_SUN_RING];
static u64 fg_sun_w[FG_SUN_RING], fg_sun_h[FG_SUN_RING], fg_sun_fmt[FG_SUN_RING], fg_sun_usage[FG_SUN_RING];
static int fg_sun_at, fg_sun_fresh, fg_sun_had; // the slot being written; written since the last present; the one before was

// Whether the mask can be read as a fraction: integer and depth formats cannot.
static BOOL fg_sun_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatR8Unorm || f == MTLPixelFormatR16Unorm || f == MTLPixelFormatR16Float || f == MTLPixelFormatR32Float
        || f == MTLPixelFormatRG8Unorm || f == MTLPixelFormatRGBA8Unorm || f == MTLPixelFormatRG16Float || f == MTLPixelFormatRG11B10Float;
}

// The texture the title's mask is to be copied into now, or nil. A later copy of the same frame goes into the same one.
static id<MTLTexture> fg_sun_keep(id<MTLTexture> mask, NSMutableArray *retain)
{
    if (!mask || mask.textureType != MTLTextureType2D || !fg_sun_format(mask.pixelFormat)) return nil;
    id<MTLTexture> t = mfx_ensure_private_tex(&fg_sun_ring[fg_sun_at], &fg_sun_w[fg_sun_at], &fg_sun_h[fg_sun_at], &fg_sun_fmt[fg_sun_at],
                                              &fg_sun_usage[fg_sun_at], mask.width, mask.height, mask.pixelFormat, MTLTextureUsageShaderRead, retain);
    if (t) fg_sun_fresh = 1;
    return t;
}

// Once a present: the masks of this frame and of the one before, nil unless both frames had one of one size.
static void fg_sun_take(id<MTLTexture> __strong *now, id<MTLTexture> __strong *before)
{
    const int last = (fg_sun_at + FG_SUN_RING - 1) % FG_SUN_RING;
    *now = *before = nil;
    if (fg_sun_fresh && fg_sun_had && fg_sun_ring[last] && fg_sun_ring[fg_sun_at].width == fg_sun_ring[last].width
        && fg_sun_ring[fg_sun_at].height == fg_sun_ring[last].height) {
        *now = fg_sun_ring[fg_sun_at];
        *before = fg_sun_ring[last];
    }
    fg_sun_had = fg_sun_fresh;
    if (fg_sun_fresh) fg_sun_at = (fg_sun_at + 1) % FG_SUN_RING;
    fg_sun_fresh = 0;
}

static NSString *const FG_SUN_SOURCE =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"// back: the part of the interval between the made picture and the current one. scale: motion as read to drawn pixels.\n"
    @"struct SunArgs { float2 scale; float back; uint flags; };\n" // flags 1: a HUD picture, 2: the HUD's cover
    @"constexpr sampler lin(coord::pixel, filter::linear, address::clamp_to_edge);\n"
    @"vertex float4 wmSunQuad(uint i [[vertex_id]]) { return float4(float2((i << 1) & 2, i & 2) * 2.0f - 1.0f, 0.0f, 1.0f); }\n"
    @"// How much of the sun arrives about output pixel p. Five places: near the camera single ones of rough road lie in the\n"
    @"// shade of a pebble.\n"
    @"static float sunAt(texture2d<float, access::sample> sun, float2 p, float2 size)\n"
    @"{\n"
    @"    float2 at = p / size * float2(sun.get_width(), sun.get_height());\n"
    @"    return 0.2f * (sun.sample(lin, at).r + sun.sample(lin, at + float2(1.5f, 0.5f)).r + sun.sample(lin, at - float2(1.5f, 0.5f)).r\n"
    @"                   + sun.sample(lin, at + float2(-0.5f, 1.5f)).r + sun.sample(lin, at - float2(-0.5f, 1.5f)).r);\n"
    @"}\n"
    @"// Motion at output pixel p, in output pixels, to where its surface was.\n"
    @"static float2 movedAt(texture2d<float, access::read> m, float2 p, float2 size, constant SunArgs &a)\n"
    @"{\n"
    @"    float2 in = float2(m.get_width(), m.get_height());\n"
    @"    float2 v = m.read(uint2(clamp(p / size * in, float2(0), in - 1.0f))).xy * a.scale;\n"
    @"    return all(isfinite(v)) && all(abs(v) <= in) ? v * size / in : float2(0);\n"
    @"}\n"
    @"static float most(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
    @"// Exactly alike in both pictures about p: what a HUD does, and a road that moves does not.\n"
    @"static bool still(texture2d<float, access::sample> cur, texture2d<float, access::sample> old, float2 p)\n"
    @"{\n"
    @"    float m = 0.0f;\n"
    @"    for (int i = -1; i <= 1; i++) m = max(m, most(abs(cur.sample(lin, p + 3.0f * i).rgb - old.sample(lin, p + 3.0f * i).rgb)));\n"
    @"    return m < 0.004f;\n"
    @"}\n"
    @"fragment half4 wmSunShadow(float4 pos [[position]], texture2d<float, access::sample> cur [[texture(0)]],\n"
    @"    texture2d<float, access::sample> old [[texture(1)]], texture2d<float, access::read> ui [[texture(2)]],\n"
    @"    texture2d<float, access::read> m [[texture(3)]], texture2d<float, access::sample> sunNow [[texture(4)]],\n"
    @"    texture2d<float, access::sample> sunWas [[texture(5)]], texture2d<float, access::read> cover [[texture(6)]],\n"
    @"    constant SunArgs &a [[buffer(0)]], device const float *scene [[buffer(1)]])\n"
    @"{\n"
    @"    if (scene[0] > 0.22f) discard_fragment(); // the settle step found a cut: the two masks are of two places\n"
    @"    float2 p = pos.xy, size = float2(cur.get_width(), cur.get_height());\n"
    @"    uint2 g = uint2(p);\n"
    @"    if ((a.flags & 1u) && any(ui.read(g) != cur.read(g))) discard_fragment();\n"
    @"    if ((a.flags & 2u) && cover.read(g).r > 0.004f) discard_fragment();\n"
    @"    float2 v = movedAt(m, p, size, a);\n"
    @"    if (dot(v, v) < 4.0f) discard_fragment();\n"
    @"    // A shadow that rides along lies at this place of the screen in both frames.\n"
    @"    float now = sunAt(sunNow, p, size), was = sunAt(sunWas, p, size);\n"
    @"    float rides = 1.0f - smoothstep(0.15f, 0.35f, abs(now - was));\n"
    @"    // And the two places the made pixel is read from lie on different sides of a shadow.\n"
    @"    float2 q = p - a.back * v, r = p + (1.0f - a.back) * v;\n"
    @"    float n = sunAt(sunNow, q, size), w = sunAt(sunWas, r, size);\n"
    @"    float torn = smoothstep(0.35f, 0.6f, abs(n - w));\n"
    @"    if (!(rides * torn > 0.0f)) discard_fragment();\n"
    @"    float want = 0.5f * (now + was);\n"
    @"    float fitN = 1.0f - smoothstep(0.2f, 0.45f, abs(n - want)), fitW = 1.0f - smoothstep(0.2f, 0.45f, abs(w - want));\n"
    @"    // Only the same ground: inside the picture and moving alike (the car keeps its place in both frames).\n"
    @"    float like = 2.0f + 0.15f * length(v);\n"
    @"    if (any(q < 0.0f) || any(q >= size) || length(movedAt(m, q, size, a) - v) > like) fitN = 0.0f;\n"
    @"    if (any(r < 0.0f) || any(r >= size) || length(movedAt(m, r, size, a) - v) > like) fitW = 0.0f;\n"
    @"    // And no HUD: it stands exactly still where the picture moves.\n"
    @"    float3 q0 = cur.sample(lin, q).rgb, r1 = old.sample(lin, r).rgb;\n"
    @"    if (dot(v, v) > 16.0f) {\n"
    @"        if (still(cur, old, q)) fitN = 0.0f;\n"
    @"        if (still(cur, old, r)) fitW = 0.0f;\n"
    @"    }\n"
    @"    if (still(cur, old, p)) discard_fragment(); // a HUD here stays as it was made\n"
    @"    float3 c = fitN >= fitW ? q0 : r1;\n"
    @"    return half4(float4(c, rides * torn * max(fitN, fitW)));\n"
    @"}\n";

typedef struct { float scale[2]; float back; uint32_t flags; } FGSunArgs;

static id<MTLRenderPipelineState> fg_sun_pso;
static MTLPixelFormat fg_sun_pso_format;
static id<MTLBuffer> fg_sun_no_cut;
static BOOL fg_sun_failed;

static BOOL fg_sun_init(MTLPixelFormat format)
{
    if (fg_sun_failed) return NO;
    if (fg_sun_pso && fg_sun_pso_format == format) return YES;
    NSError *e = nil;
    static id<MTLLibrary> lib;
    if (!lib) lib = [device newLibraryWithSource:FG_SUN_SOURCE options:nil error:&e];
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"wmSunQuad"];
    d.fragmentFunction = [lib newFunctionWithName:@"wmSunShadow"];
    MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
    c.pixelFormat = format;
    c.blendingEnabled = YES;
    c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    c.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
    id<MTLRenderPipelineState> p = d.vertexFunction && d.fragmentFunction ? [device newRenderPipelineStateWithDescriptor:d error:&e] : nil;
    if (p && !fg_sun_no_cut) {
        fg_sun_no_cut = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (fg_sun_no_cut) { memset(fg_sun_no_cut.contents, 0, 16); make_resident(fg_sun_no_cut); residency_commit_dirty(NULL); } // made mid-frame
    }
    if (!p || !fg_sun_no_cut) {
        fprintf(stderr, "hayt_metal: FG sun shadow: %s\n", e.localizedDescription.UTF8String ?: "not made");
        fg_sun_failed = YES;
        return NO;
    }
    fg_sun_pso = p;
    fg_sun_pso_format = format;
    return YES;
}

// One made picture's inputs. `ui`: the picture with the HUD where `current` is without it, else nil; `cover`: the HUD's
// alpha where the made picture has the HUD on top of the scene (fg-scene.h), else nil; `cut`: the settle step's scene
// check, else nil.
typedef struct {
    __unsafe_unretained id<MTLTexture> current, previous, ui, motion, now, before, cover;
    __unsafe_unretained id<MTLBuffer> cut;
    float sx, sy;
} FGSunPass;

#if HAYT_HAVE_MTL4
// Over `made` (a render target), `back` of the interval before the current picture. `push` puts bytes where the GPU
// reads them. `wait`: the fence the made picture's passes updated, nil when they are told apart by queue barriers only.
static BOOL fg_sun_encode(id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at, const FGSunPass *s, id<MTLTexture> made, float back,
                          u64 (^push)(const void *, size_t), id<MTLFence> wait) API_AVAILABLE(macos(26.0))
{
    if (!made || !s->now || !s->before || !(made.usage & MTLTextureUsageRenderTarget) || !fg_sun_init(made.pixelFormat)) return NO;
    const FGSunArgs args = { { s->sx, s->sy }, back, (s->ui ? 1u : 0u) | (s->cover ? 2u : 0u) };
    const u64 at_args = push(&args, sizeof(args));
    if (!at_args) return NO;
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    pass.colorAttachments[0].texture = made;
    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass];
    if (!re) return NO;
    if (wait) [re waitForFence:wait beforeEncoderStages:MTLStageFragment];
    [re barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [re setRenderPipelineState:fg_sun_pso];
    [at setTexture:s->current.gpuResourceID atIndex:0];
    [at setTexture:s->previous.gpuResourceID atIndex:1];
    [at setTexture:(s->ui ?: s->current).gpuResourceID atIndex:2];
    [at setTexture:s->motion.gpuResourceID atIndex:3];
    [at setTexture:s->now.gpuResourceID atIndex:4];
    [at setTexture:s->before.gpuResourceID atIndex:5];
    [at setTexture:(s->cover ?: s->current).gpuResourceID atIndex:6];
    [at setAddress:at_args atIndex:0];
    [at setAddress:(s->cut ?: fg_sun_no_cut).gpuAddress atIndex:1];
    [re setArgumentTable:at atStages:MTLRenderStageFragment];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (wait) [re updateFence:wait afterEncoderStages:MTLStageFragment];
    [re endEncoding];
    return YES;
}
#endif
