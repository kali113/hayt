// The contact darkening's noise, smoothed right after its pass (crates/hayt-gpu/src/cones_smooth.rs, K_AMBIENT's
// pass 8). Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// The title's contact darkening (its "screen-space bent cones") looks in two directions a pixel, other ones each frame,
// and leaves the noise to its averaging over frames. The road a moving car has just left, or the ground at a walking
// person's feet, has no frames before it, so the noise shows there as dark specks. Its picture is smoothed over
// neighbours on the same surface, 7 x 7 pixels in two rounds of 3 x 3.
#pragma once

static const char *CONES_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Args { uint2 size; int step; float tolerance; };\n"
    "// The cone: a direction, as long as the place is open. Each direction counts alike, as in the title's own filling.\n"
    "kernel void smooth_cones(texture2d<float, access::read> from [[texture(0)]], texture2d<float, access::read> depth [[texture(1)]],\n"
    "                         texture2d<float, access::write> to [[texture(2)]], constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]])\n"
    "{\n"
    "    if (any(p >= a.size)) return;\n"
    "    const int2 last = int2(a.size) - 1, c = int2(p);\n"
    "    const float2 k = float2(depth.get_width(), depth.get_height()) / float2(a.size);\n"
    "    #define NEAR(q) abs(depth.read(uint2((float2(q) + 0.5f) * k)).x)\n"
    "    const float4 own = from.read(p);\n"
    "    const float d = NEAR(c);\n"
    "    if (d <= 0.0f) { to.write(own, p); return; } // the sky\n"
    "    // A plane's depth, as stored, is linear over the screen: how it goes on from here, by the nearer of both sides.\n"
    "    const float r = NEAR(min(c + int2(1, 0), last)) - d, l = d - NEAR(max(c - int2(1, 0), int2(0)));\n"
    "    const float b = NEAR(min(c + int2(0, 1), last)) - d, t = d - NEAR(max(c - int2(0, 1), int2(0)));\n"
    "    const float2 slope = float2(abs(r) < abs(l) ? r : l, abs(b) < abs(t) ? b : t);\n"
    "    float3 way = 0; float open = 0, sum = 0;\n"
    "    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {\n"
    "        const int2 o = int2(x, y) * a.step, q = c + o;\n"
    "        if (any(q < 0) || any(q > last)) continue;\n"
    "        const float off = abs(NEAR(q) - (d + dot(slope, float2(o)))) / d;\n"
    "        const float w = saturate(1.0f - off / a.tolerance) * (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f);\n"
    "        if (w <= 0.0f) continue;\n"
    "        const float3 v = from.read(uint2(q)).xyz * 2.0f - 1.0f;\n"
    "        const float n = length(v);\n"
    "        way += v * (w / max(n, 1e-4f)); open += w * n; sum += w;\n"
    "    }\n"
    "    const float n = length(way);\n"
    "    to.write(sum > 0.0f && n > 1e-4f ? float4(way * (open / sum / n) * 0.5f + 0.5f, own.w) : own, p);\n"
    "}\n";

#ifndef CONES_SOURCE_ONLY
#define CONES_PASS 8
// One round's arguments, as cones_smooth.rs writes them: width, height, step, tolerance.
#define CONES_ARGS 16

static id<MTLComputePipelineState> cones_pipeline(void)
{
    static id<MTLComputePipelineState> pipeline;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(CONES_SOURCE) options:nil error:&e];
        id<MTLFunction> f = [lib newFunctionWithName:@"smooth_cones"];
        if (f) pipeline = [device newComputePipelineStateWithFunction:f error:&e];
        if (!pipeline) fprintf(stderr, "hayt_metal: contact shadow smoothing: %s\n", e.localizedDescription.UTF8String ?: "not made");
    });
    return pipeline;
}

// A picture like the cones', for between the rounds.
static id<MTLTexture> cones_between(id<MTLTexture> cones, NSMutableArray *cb_retain)
{
    static id<MTLTexture> kept;
    static u64 w, h, format, usage;
    return mfx_ensure_private_tex(&kept, &w, &h, &format, &usage, cones.width, cones.height, cones.pixelFormat,
                                  MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
}

// How many rounds the command's operands `o` ask for: an even number, so that the last one writes the cones; 0: none can be.
static int cones_rounds(const u64 *o)
{
    return o[1] && o[2] && o[7] && o[8] && o[8] % (2 * CONES_ARGS) == 0 ? (int)(o[8] / CONES_ARGS) : 0;
}
#endif
