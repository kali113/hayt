// The title's HUD in its HDR10 picture, at the paper white (`HAYT_HDR_PAPER_WHITE`, hdr.h). Adapted from earlier
// GPL-3.0-or-later projects (see NOTICE).
//
// With HDR on the picture the title presents already holds the HUD: the title draws the scene in light (RG11B10Float),
// its HUD into a cleared RGBA8 layer, and the layer over the scene in one draw, with the layer's white at the title's
// own paper white (300 nits until its sliders change), well over SDR white. Just before that draw the layer's light is
// multiplied by paper white / title white; its alpha is not, so panels stay as see-through as they were. The layer
// holds eight bits, so the HUD can be made darker this way, never brighter. The passes are the ones fg-scene.h takes
// for frame generation, known by their order, formats and sizes; where they are not found (a menu, another layout)
// nothing changes. A HUD plane the title presents on its own is shown at the paper white already (out_colour).
// Both queues (mtl4-cmd-submit.h, bridge-submit.h), with or without frame generation; every Apple family. SDR output:
// nothing here runs. Not measured or played by Hayt.
// Included once, after fg-scene.h.
#pragma once

// The title's paper white where the present says none: its curve's own until its sliders change.
#define HDR_HUD_TITLE_WHITE 300.0

static NSUInteger hdr_hud_w, hdr_hud_h; // the last HDR10 picture presented; 0: none
static double hdr_hud_white;            // the title's paper white then, in nits
static double hdr_hud_k = 1.0;          // what the light of the HUD's layer is multiplied by; 1: left alone
static const void *hdr_hud_scene;       // this frame's scene, compared only
static id<MTLTexture> hdr_hud_layer;    // the layer cleared after it, kept: its draw may come in a later submission

// After each present, under submit_lock: the next frame starts. `pq`: the picture was the title's HDR10 plane, which
// only HDR output presents.
static void hdr_hud_next(id<MTLTexture> src, BOOL pq, u64 title_white)
{
    hdr_hud_w = pq ? src.width : 0;
    hdr_hud_h = pq ? src.height : 0;
    hdr_hud_white = title_white >= 80 && title_white <= 1000 ? (double)title_white : HDR_HUD_TITLE_WHITE;
    hdr_hud_k = pq ? fmin((double)hdr_paper_white() / hdr_hud_white, 1.0) : 1.0;
    hdr_hud_scene = NULL;
    hdr_hud_layer = nil;
}

// A layer the picture's size, or a little more or less in proportion (the title rounds).
static BOOL hdr_hud_size(NSUInteger w, NSUInteger h)
{
    if (w < hdr_hud_w || h < hdr_hud_h || w > 4 * hdr_hud_w || h > 4 * hdr_hud_h) return NO;
    NSUInteger a = w * hdr_hud_h, b = h * hdr_hud_w;
    return (a > b ? a - b : b - a) <= w + hdr_hud_w;
}

// Whether the pass `o` (its commands from `at`) puts the layer over the scene. Changes nothing.
static BOOL hdr_hud_over(const u64 *o, const u64 *w, u64 at, u64 count)
{
    if (!hdr_hud_layer || !o[0] || o[1] || (o[2] & 0xffff)) return NO;
    __unsafe_unretained id<MTLTexture> t = OBJ(o[0]);
    return t.pixelFormat == MTLPixelFormatRG11B10Float && t.width == hdr_hud_w && t.height == hdr_hud_h
        && (__bridge const void *)(t.parentTexture ?: t) == hdr_hud_scene && fg_scene_one_draw(w, at, count);
}

// Each render pass in order, before it is encoded; under submit_lock. The HUD's layer when this pass puts it over the
// scene, to be dimmed first, else nil.
static id<MTLTexture> hdr_hud_pass(const u64 *o, const u64 *w, u64 at, u64 count)
{
    if (hdr_hud_k >= 1.0) return nil;
    if (hdr_hud_over(o, w, at, count)) {
        id<MTLTexture> layer = hdr_hud_layer;
        hdr_hud_layer = nil; // once a frame: a second draw of the layer finds it dimmed already
        hdr_hud_scene = NULL;
        static u64 found;
        if (++found == 1)
            fprintf(stderr, "hayt_metal: HAYT_HDR: the title's HUD at %.0f nits, from %.0f\n", (double)hdr_paper_white(), hdr_hud_white);
        return layer;
    }
    __unsafe_unretained id<MTLTexture> t = o[0] ? OBJ(o[0]) : nil;
    if (!t || o[1] || t.sampleCount != 1) return nil;
    const MTLPixelFormat f = t.pixelFormat;
    if (f == MTLPixelFormatRG11B10Float && t.width == hdr_hud_w && t.height == hdr_hud_h) {
        hdr_hud_scene = (__bridge const void *)(t.parentTexture ?: t);
        hdr_hud_layer = nil;
    } else if ((f == MTLPixelFormatRGBA8Unorm || f == MTLPixelFormatRGBA8Unorm_sRGB) && (o[2] & 0xff) == 1 && hdr_hud_scene
               && (t.usage & MTLTextureUsageRenderTarget) && hdr_hud_size(t.width, t.height)) {
        hdr_hud_layer = t;
    }
    return nil;
}

// The pipeline that multiplies what a target of `format` holds by the blend colour, its alpha by one.
static id<MTLRenderPipelineState> hdr_hud_pipeline(MTLPixelFormat format)
{
    static id<MTLRenderPipelineState> made[2];
    static BOOL failed;
    const int i = format == MTLPixelFormatRGBA8Unorm_sRGB;
    if (made[i] || failed) return made[i];
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct V { float4 position [[position]]; };\n"
        "vertex V hud_v(uint i [[vertex_id]]) {\n"
        "    V v; v.position = float4(float((i << 1) & 2u) * 2.0 - 1.0, float(i & 2u) * 2.0 - 1.0, 0.0, 1.0); return v;\n"
        "}\n"
        "fragment float4 hud_f() { return float4(0.0); }\n" options:nil error:&e];
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"hud_v"];
    d.fragmentFunction = [library newFunctionWithName:@"hud_f"];
    MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
    c.pixelFormat = format;
    c.blendingEnabled = YES;
    c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = MTLBlendFactorZero;
    c.destinationRGBBlendFactor = MTLBlendFactorBlendColor;
    c.destinationAlphaBlendFactor = MTLBlendFactorOne;
    made[i] = library ? [device newRenderPipelineStateWithDescriptor:d error:&e] : nil;
    if (!made[i]) {
        failed = YES;
        fprintf(stderr, "hayt_metal: HAYT_HDR: HUD not dimmed, no pipeline: %s\n", e.localizedDescription.UTF8String ?: "?");
    }
    return made[i];
}

// The blend colour for a target of `format`: an sRGB target blends in light, a plain one blends the stored values, which
// the title reads as gamma 2.2.
static float hdr_hud_blend(MTLPixelFormat format)
{
    return (float)(format == MTLPixelFormatRGBA8Unorm_sRGB ? hdr_hud_k : pow(hdr_hud_k, 1.0 / 2.2));
}

// The pass that dims `layer`, loaded and stored; the caller sets its fences around hdr_hud_draw.
static void hdr_hud_attach(MTLRenderPassColorAttachmentDescriptor *a, id<MTLTexture> layer)
{
    a.texture = layer;
    a.loadAction = MTLLoadActionLoad;
    a.storeAction = MTLStoreActionStore;
}
