// SPDX-License-Identifier: GPL-3.0-or-later
// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// `HAYT_METALFX_DROPS` (on; `0` off): raindrops no longer leave small grey boxes in MetalFX's picture.
//
// A raindrop is one or two points wide, falls by dozens of points from one frame to the next and says so in the title's motion
// texture. MetalFX's temporal scaler lets the nearest thing around a point say where that point was, which is right for the edge
// of a car. Around a drop it fetches a box of five points from where the drop was, far away, and shows whatever was there. So the
// scaler gets a depth of its own, in which something that thin and that fast is as far away as what is behind it: the drop still
// says where it was itself, but nobody else listens to it. The title's depth is never written, and only the scaler reads this one
// (not FSR 4, not frame generation). A drop goes the way it is long, as every streak does; a post or fence driven past goes across
// itself and is left alone. A wire along the road goes along itself and is taken for a drop; nobody has compared that in a drive.
// Nothing here knows rain by program or mask, only by depth and motion. Every Apple family; the author's cost, none measured here:
// 0.09 ms at 1280x720 on an M5 Pro. tools/tests/mfx-drops.sh runs it on made-up pictures.

// `drop_past`: a point went another way than one beside it, by `least` points or more and not mostly towards it (`across` lies
// between them, `along` athwart); no number, or far outside the picture, is no drop. `drop_depth`: 1 is near, 0 endlessly far;
// the farther side's, if it is nearer than both. `drop_reach`: how far away the sides are, a drop being wider in a larger picture.
static const char *MFX_DROP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static bool drop_past(float across, float along, float least) {\n"
    "    const float a = across * across, b = along * along;\n"
    "    return a + b >= least * least && b >= a && a + b < 4096.0f * 4096.0f; }\n"
    "static float drop_depth(float own, float a, float b) { return own > a && own > b ? fmin(a, b) : own; }\n"
    "static int drop_reach(int height) { return height >= 1080 ? height / 360 : 2; }\n"
    "struct Args { uint2 size; float2 scale; float least; float far_z; float2 pad; };\n"
    "typedef texture2d<float, access::read> Picture;\n"
    "typedef depth2d<float, access::read> Deep;\n"
    "static float at(Deep deep, uint2 p) { return deep.read(p); }\n"
    "static float at(Picture deep, uint2 p) { return deep.read(p).r; }\n"
    "template <class D> static float seen(D deep, Picture motion, uint2 p, constant Args &a) {\n"
    "    const float own = at(deep, p);\n"
    "    if (!(own > a.far_z)) return own;\n"
    "    const float2 m = motion.read(p).xy * a.scale;\n"
    "    const int2 last = int2(a.size) - 1;\n"
    "    for (int way = 0; way < 2; way++) {\n"     // first left and right of it, then above and below
    "        const int2 to = (way ? int2(0, 1) : int2(1, 0)) * drop_reach(int(a.size.y));\n"
    "        const uint2 one = uint2(max(int2(p) - to, int2(0))), other = uint2(min(int2(p) + to, last));\n"
    "        const float2 n = m - motion.read(one).xy * a.scale;\n"
    "        if (!drop_past(way ? n.y : n.x, way ? n.x : n.y, a.least)) continue;\n"
    "        const float2 o = m - motion.read(other).xy * a.scale;\n"
    "        if (drop_past(way ? o.y : o.x, way ? o.x : o.y, a.least)) return drop_depth(own, at(deep, one), at(deep, other));\n"
    "    }\n"
    "    return own; }\n"
    "#define DROPS(NAME, DEEP) \\\n"
    "kernel void NAME(DEEP deep [[texture(0)]], Picture motion [[texture(1)]], texture2d<float, access::write> to [[texture(2)]], \\\n"
    "                 constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) \\\n"
    "{ if (all(p < a.size)) to.write(float4(seen(deep, motion, p, a), 0.0f, 0.0f, 0.0f), p); }\n"
    "DROPS(mfx_drops, Deep)\n"
    "DROPS(mfx_drops_r32f, Picture)\n";

// The part of the picture in use; from the title's numbers to points; how unlike what is beside it a drop moves at least; beyond
// this depth (20 metres with the title's near plane) nothing is looked at.
struct mfx_drop_args { uint32_t w, h; float scale_x, scale_y, least, far_z, pad[2]; };
enum { MFX_DROP_FAR = 20 };

// What the pass is told; 0: this frame's depth goes to the scaler as it is. Only where near is 1 (flag 8) and the motion is as
// large as the picture (flag 2 is not). `least`: 8 points a frame at 720 lines.
static int mfx_drop_fit(struct mfx_drop_args *a, uint64_t flags, uint32_t w, uint32_t h, uint64_t depth_w, uint64_t depth_h,
                        uint64_t motion_w, uint64_t motion_h, float scale_x, float scale_y, float near_z)
{
    const int at_output_size = (flags & 0x2ull) != 0, reversed = (flags & 0x8ull) != 0;
    if (at_output_size || !reversed || !w || !h || depth_w < w || depth_h < h || motion_w < w || motion_h < h
        || !isfinite(scale_x) || !isfinite(scale_y)) return 0;
    *a = (struct mfx_drop_args){ .w = w, .h = h, .scale_x = scale_x, .scale_y = scale_y, .least = 8.0f * (float)h / 720.0f,
                                 .far_z = near_z > 0.0f && isfinite(near_z) ? near_z / (float)MFX_DROP_FAR : 0.0f };
    return 1;
}

// 0: from a depth texture; 1: from one that is R32Float.
static id<MTLComputePipelineState> mfx_drop_pipeline(int i)
{
    static id<MTLComputePipelineState> pso[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;     // a motion may be no number
        id<MTLLibrary> lib = [device newLibraryWithSource:@(MFX_DROP_SOURCE) options:options error:&e];
        for (int k = 0; k < 2; k++) {
            id<MTLFunction> f = [lib newFunctionWithName:k ? @"mfx_drops_r32f" : @"mfx_drops"];
            if (f) pso[k] = [device newComputePipelineStateWithFunction:f error:&e];
            if (!pso[k]) fprintf(stderr, "hayt_metal: HAYT_METALFX_DROPS: no kernel (%s), MetalFX gets the title's depth\n", e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pso[i];
}

static int mfx_drops_setting(void)
{
    static int on;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ const char *e = getenv("HAYT_METALFX_DROPS"); on = e && !strcmp(e, "1"); });
    return on;
}

// The depth to hand MetalFX's scaler instead of `depth`, to be filled by mfx_drop_pipeline(`*from_r32f`) from `depth` (texture 0)
// and `motion` (1) into it (2) with `*a`; nil: the title's depth goes to the scaler as it is. The caller sees to it that FSR 4
// does not read it. `scale`: the signed motion scale the scaler is told.
static id<MTLTexture> mfx_drops_depth(struct mfx_drop_args *a, int *from_r32f, id<MTLTexture> depth, id<MTLTexture> motion, uint64_t flags,
                                      uint32_t in_w, uint32_t in_h, float scale_x, float scale_y, float near_z, NSMutableArray *cb_retain)
{
    static __strong id<MTLTexture> laid;
    static u64 w, h, format, usage;
    const int r32f = depth.pixelFormat == MTLPixelFormatR32Float;
    if (!mfx_drops_setting() || !(r32f || mfx_is_depth_format(depth.pixelFormat)) || !(depth.usage & MTLTextureUsageShaderRead)
        || !(motion.usage & MTLTextureUsageShaderRead)
        || !mfx_drop_fit(a, flags, in_w, in_h, depth.width, depth.height, motion.width, motion.height, scale_x, scale_y, near_z)
        || !mfx_drop_pipeline(r32f)) return nil;
    *from_r32f = r32f;
    return mfx_ensure_private_tex(&laid, &w, &h, &format, &usage, depth.width, depth.height, MTLPixelFormatR32Float,
                                  MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
}
