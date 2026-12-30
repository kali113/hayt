// Whole wires in made frames: where the redrawn wires (wire-overlay.h) run and the scene's depth has a gap, the settle
// step is given the wire's depth and its motion. Adapted from earlier GPL-3.0-or-later projects (see NOTICE). Included
// by bridge-submit.h before mtl4-fx.h.
//
// A wire thinner than a drawn pixel is in the depth in pieces only. In the gaps a made frame took the motion of what is
// behind it, and the wire came out dashed. The overlay has each wire whole, with its depth. A wire hangs still, so it
// moves as the camera's own motion moves a still thing that near: that is fitted to the title's motion and depth.
// Only the made frames' copies of depth and motion are changed. Without the overlay's depth, or a fit, they are as taken.
#pragma once

static id<MTLTexture> fg_wire_ring[3];
static u64 fg_wire_w[3], fg_wire_h[3], fg_wire_fmt[3], fg_wire_usage[3];
static int fg_wire_at, fg_wire_fresh; // the slot being written; written since the last present

// The texture of the drawn size that this frame's wires are to be noted in (kernel wmWireNear), or nil.
static id<MTLTexture> fg_wire_keep(NSUInteger w, NSUInteger h, NSMutableArray *retain)
{
    if (!w || !h || w > 8192 || h > 8192) return nil;
    id<MTLTexture> t = mfx_ensure_private_tex(&fg_wire_ring[fg_wire_at], &fg_wire_w[fg_wire_at], &fg_wire_h[fg_wire_at], &fg_wire_fmt[fg_wire_at],
                                              &fg_wire_usage[fg_wire_at], w, h, MTLPixelFormatR32Float,
                                              MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, retain);
    if (t) fg_wire_fresh = 1;
    return t;
}

// Once a present: this frame's wires, or nil.
static id<MTLTexture> fg_wire_take(void)
{
    if (!fg_wire_fresh) return nil;
    id<MTLTexture> t = fg_wire_ring[fg_wire_at];
    fg_wire_at = (fg_wire_at + 1) % 3;
    fg_wire_fresh = 0;
    return t;
}

static NSString *const FG_WIRE_SOURCE =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"// How near the nearest wire over each drawn pixel is (the overlay's depth is larger the nearer, either way), 0: none.\n"
    @"kernel void wmWireNear(texture2d<float, access::read> wire [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],\n"
    @"                       uint2 g [[thread_position_in_grid]])\n"
    @"{\n"
    @"    float2 from = float2(wire.get_width(), wire.get_height()), to = float2(out.get_width(), out.get_height());\n"
    @"    uint2 a = uint2(float2(g) * from / to), b = uint2(min(ceil(float2(g + 1) * from / to), from));\n"
    @"    float near = 0.0f;\n"
    @"    for (uint y = a.y; y < b.y; y++) for (uint x = a.x; x < b.x; x++) near = max(near, wire.read(uint2(x, y)).r);\n"
    @"    out.write(near, g);\n"
    @"}\n"
    @"struct WireArgs { float2 scale; float f, aspect; uint reverse; };\n" // scale: motion as read to drawn pixels
    @"// The camera's motion as a still scene shows it: at a place (x, y) of the picture, in focal lengths, with nearness d,\n"
    @"// u = d (c0 + x c2) + x y c3 - (1 + x x) c4 + y c5 and v = d (c1 + y c2) + (1 + y y) c3 - x y c4 - x c5.\n"
    @"static void rows(float2 at, float d, thread float *u, thread float *v)\n"
    @"{\n"
    @"    float x = at.x, y = at.y;\n"
    @"    u[0] = d; u[1] = 0; u[2] = d * x; u[3] = x * y; u[4] = -(1 + x * x); u[5] = y;\n"
    @"    v[0] = 0; v[1] = d; v[2] = d * y; v[3] = 1 + y * y; v[4] = -x * y; v[5] = -x;\n"
    @"}\n"
    @"static float2 seen(float2 p, float2 size, constant WireArgs &a) { return (p - 0.5f * size) * float2(a.aspect, 1) / a.f; }\n"
    @"static float2 moves(device const float *c, float2 at, float d)\n" // in drawn pixels, but for f and the aspect
    @"{\n"
    @"    float u[6], v[6]; rows(at, d, u, v);\n"
    @"    float2 m = 0;\n"
    @"    for (int i = 0; i < 6; i++) m += float2(u[i], v[i]) * c[i];\n"
    @"    return m;\n"
    @"}\n"
    @"// Least squares over 48 x 32 places, three rounds, a place that does not fit (a car, a person) counting less each\n"
    @"// time. fit: the six, then 1 if half the places or more fit to within a pixel.\n"
    @"kernel void wmEgo(texture2d<float, access::read> depth [[texture(0)]], texture2d<float, access::read> m [[texture(1)]],\n"
    @"                  constant WireArgs &a [[buffer(0)]], device float *fit [[buffer(1)]], uint me [[thread_index_in_threadgroup]])\n"
    @"{\n"
    @"    threadgroup float sums[128][27];\n"
    @"    threadgroup uint2 votes[128];\n"
    @"    float2 size = float2(depth.get_width(), depth.get_height()), px = float2(a.f / a.aspect, a.f);\n"
    @"    for (int round = 0; round < 4; round++) {\n" // the fourth only counts
    @"        float s[27] = {0};\n"
    @"        uint2 n = 0;\n"
    @"        for (uint j = me; j < 48 * 32; j += 128) {\n"
    @"            uint2 p = uint2((float2(j % 48, j / 48) + 0.5f) * size / float2(48, 32));\n"
    @"            float2 v = m.read(p).xy * a.scale;\n"
    @"            float z = depth.read(p).r, d = a.reverse ? z : 1 - z;\n"
    @"            if (!all(isfinite(v)) || any(abs(v) > 0.25f * size) || !isfinite(d)) continue;\n"
    @"            float2 at = seen(float2(p) + 0.5f, size, a), want = v / px;\n"
    @"            float w = 1;\n"
    @"            if (round) {\n"
    @"                float miss = length((moves(fit, at, d) - want) * px);\n"
    @"                n += uint2(miss < 1.0f, 1);\n"
    @"                w = 1.0f / max(miss * miss, 0.0625f);\n"
    @"            }\n"
    @"            float u_[6], v_[6]; rows(at, d, u_, v_);\n"
    @"            int k = 0;\n"
    @"            for (int r = 0; r < 6; r++) for (int c = r; c < 6; c++) s[k++] += w * (u_[r] * u_[c] + v_[r] * v_[c]);\n"
    @"            for (int r = 0; r < 6; r++) s[k++] += w * (u_[r] * want.x + v_[r] * want.y);\n"
    @"        }\n"
    @"        for (int k = 0; k < 27; k++) sums[me][k] = s[k];\n"
    @"        votes[me] = n;\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    @"        if (me == 0) {\n"
    @"            float t[27] = {0}; uint2 all_ = 0;\n"
    @"            for (int i = 0; i < 128; i++) { for (int k = 0; k < 27; k++) t[k] += sums[i][k]; all_ += votes[i]; }\n"
    @"            if (round == 3) fit[6] = all_.y >= 256 && 2 * all_.x >= all_.y ? 1.0f : 0.0f;\n"
    @"            else {\n"
    @"                float A[6][7], scale_[6]; int k = 0;\n"
    @"                for (int r = 0; r < 6; r++) for (int c = r; c < 6; c++) A[r][c] = A[c][r] = t[k++];\n"
    @"                for (int r = 0; r < 6; r++) A[r][6] = t[k++];\n"
    @"                for (int r = 0; r < 6; r++) scale_[r] = A[r][r] > 1e-20f ? rsqrt(A[r][r]) : 0.0f;\n" // columns of one size
    @"                for (int r = 0; r < 6; r++) { for (int c = 0; c < 6; c++) A[r][c] *= scale_[r] * scale_[c]; A[r][6] *= scale_[r]; A[r][r] += 1e-5f; }\n"
    @"                for (int i = 0; i < 6; i++) for (int r = i + 1; r < 6; r++) { float q = A[r][i] / A[i][i]; for (int c = i; c < 7; c++) A[r][c] -= q * A[i][c]; }\n"
    @"                float x[6];\n"
    @"                for (int i = 5; i >= 0; i--) { float v = A[i][6]; for (int c = i + 1; c < 6; c++) v -= A[i][c] * x[c]; x[i] = v / A[i][i]; }\n"
    @"                for (int i = 0; i < 6; i++) fit[i] = x[i] * scale_[i];\n"
    @"            }\n"
    @"        }\n"
    @"        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
    @"    }\n"
    @"}\n"
    @"// Where a wire is in front of what the depth has, its depth and the motion of a still thing that near.\n"
    @"kernel void wmWireFill(texture2d<float, access::read> wire [[texture(2)]], texture2d<float, access::read_write> depth [[texture(0)]],\n"
    @"                       texture2d<float, access::write> m [[texture(1)]], constant WireArgs &a [[buffer(0)]],\n"
    @"                       device const float *fit [[buffer(1)]], uint2 g [[thread_position_in_grid]])\n"
    @"{\n"
    @"    float w = wire.read(g).r, z = depth.read(g).r;\n"
    @"    if (!(w > 0.0f) || !(w > 1.02f * (a.reverse ? z : 1 - z)) || !(fit[6] > 0.0f)) return;\n"
    @"    float2 size = float2(depth.get_width(), depth.get_height());\n"
    @"    float2 v = moves(fit, seen(float2(g) + 0.5f, size, a), w) * float2(a.f / a.aspect, a.f);\n"
    @"    if (!all(isfinite(v)) || any(abs(v) > 0.25f * size)) return;\n"
    @"    depth.write(float4(a.reverse ? w : 1 - w), g);\n"
    @"    m.write(float4(v / a.scale, 0, 0), g);\n"
    @"}\n";

typedef struct { float scale[2]; float f, aspect; uint32_t reverse; } FGWireArgs;

static id<MTLComputePipelineState> fg_wire_near_pso, fg_ego_pso, fg_wire_fill_pso;
static id<MTLBuffer> fg_ego_fit;

static BOOL fg_wire_init(void)
{
    static BOOL tried;
    if (tried) return fg_wire_fill_pso != nil;
    tried = YES;
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:FG_WIRE_SOURCE options:nil error:&e];
    id<MTLComputePipelineState> pso[3] = { nil, nil, nil };
    NSString *const names[3] = { @"wmWireNear", @"wmEgo", @"wmWireFill" };
    for (int i = 0; i < 3; i++) {
        id<MTLFunction> f = [lib newFunctionWithName:names[i]];
        if (f) pso[i] = [device newComputePipelineStateWithFunction:f error:&e];
    }
    fg_ego_fit = [device newBufferWithLength:32 options:MTLResourceStorageModePrivate];
    if (!pso[0] || !pso[1] || !pso[2] || pso[1].maxTotalThreadsPerThreadgroup < 128 || !fg_ego_fit) {
        fprintf(stderr, "hayt_metal: FG wires: %s\n", e.localizedDescription.UTF8String ?: "not made");
        return NO;
    }
    make_resident(fg_ego_fit);
    residency_commit_dirty(NULL); // made mid-frame
    fg_wire_near_pso = pso[0];
    fg_ego_pso = pso[1];
    fg_wire_fill_pso = pso[2];
    return YES;
}

#if HAYT_HAVE_MTL4
// Into `depth` and `motion` (this frame's copies for the made frames), where `wire` (fg_wire_keep's) is in front.
// `f`: the focal length in drawn pixels. The same fences as around the step's other passes; `wait` as in fg_sun_encode.
static BOOL fg_wire_encode(id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at, id<MTLTexture> depth, id<MTLTexture> motion,
                           id<MTLTexture> wire, float sx, float sy, float f, float aspect, BOOL reverse,
                           u64 (^push)(const void *, size_t), id<MTLFence> wait) API_AVAILABLE(macos(26.0))
{
    const MTLTextureUsage both = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!wire || wire.width != depth.width || wire.height != depth.height || motion.width != depth.width || motion.height != depth.height
        || depth.pixelFormat != MTLPixelFormatR32Float || (depth.usage & both) != both || (motion.usage & both) != both
        || !(f > 0) || !sx || !sy || !fg_wire_init()) return NO;
    const FGWireArgs args = { { sx, sy }, f, aspect, reverse ? 1u : 0u };
    const u64 at_args = push(&args, sizeof(args));
    if (!at_args) return NO;
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return NO;
    if (wait) [ce waitForFence:wait beforeEncoderStages:MTLStageDispatch];
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [ce setArgumentTable:at];
    [at setTexture:depth.gpuResourceID atIndex:0];
    [at setTexture:motion.gpuResourceID atIndex:1];
    [at setTexture:wire.gpuResourceID atIndex:2];
    [at setAddress:at_args atIndex:0];
    [at setAddress:fg_ego_fit.gpuAddress atIndex:1];
    [ce setComputePipelineState:fg_ego_pso];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [ce setComputePipelineState:fg_wire_fill_pso];
    [ce dispatchThreads:MTLSizeMake(depth.width, depth.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if (wait) [ce updateFence:wait afterEncoderStages:MTLStageDispatch];
    [ce endEncoding];
    return YES;
}
#endif
