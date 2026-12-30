// `HAYT_WIRE_OVERLAY` (crates/hayt-gpu/src/metal/wire_overlay.rs): overhead wires drawn again at output
// resolution. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// make_graphics with kind flag WIRE_OVERLAY builds the title's vertex or mesh program with the coverage
// fragment program below in place of the title's. It writes a coverage weight, faded with view distance
// near / z when fade > 0, and the wire's depth (1 - depth unless flags bit 0, reversed: the nearest is the
// largest either way). The title's mesh program hands its pixel program the wire's opacity in TEXCOORD0.w,
// and that one drops pixels by it against a noise pattern, so the weight is also scaled by
// saturate(TEXCOORD0.w * opacity) (opacity > 0), as the title's cable programs (the only ones seen here)
// have it; where the pipeline is refused with it, it is made without. Its arguments are the fragment root
// arguments (buffer 2). K_WIRE_RESOLVE then darkens the upscaled output by the coverage where the wire is
// not behind the scene.

#define WIRE_OVERLAY (1ull << 34)

static const char *WIRE_OVERLAY_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant bool has_opacity [[function_constant(0)]];\n"
    "struct WireIn { float4 pos [[position]]; float4 tex0 [[user(texcoord0), function_constant(has_opacity)]]; };\n"
    "struct WireArgs { float near_z; float fade; float weight; float opacity; uint flags; uint pad[3]; };\n"
    "struct WireOut { half4 coverage [[color(0)]]; float depth [[color(1)]]; };\n"
    "fragment WireOut hayt_wire_overlay(WireIn in [[stage_in]], constant WireArgs &a [[buffer(2)]]) {\n"
    "    float z = in.pos.z;\n"
    "    float w = a.weight;\n"
    "    if (a.fade > 0.0f && z > 0.0f) w *= saturate((a.fade - a.near_z / z) / (0.5f * a.fade));\n"
    "    if (has_opacity && a.opacity > 0.0f) w *= saturate(in.tex0.w * a.opacity);\n"
    "    if (!(w > 0.0f)) discard_fragment();\n"
    "    return { half4(half(w), 0.0h, 0.0h, 0.0h), (a.flags & 1u) != 0u ? z : 1.0f - z };\n"
    "}\n";

static id<MTLFunction> wire_overlay_fragment(int opacity, char *err, size_t errlen)
{
    static id<MTLFunction> fns[2];
    static dispatch_once_t once;
    static char why[200];
    dispatch_once(&once, ^{
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_1;
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(WIRE_OVERLAY_SOURCE) options:o error:&e];
        for (int i = 0; i < 2; i++) {
            bool on = i != 0;
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            [v setConstantValue:&on type:MTLDataTypeBool atIndex:0];
            fns[i] = [lib newFunctionWithName:@"hayt_wire_overlay" constantValues:v error:&e];
            if (!fns[i]) snprintf(why, sizeof(why), "wire overlay fragment: %s", e.localizedDescription.UTF8String ?: "no function");
        }
    });
    if (!fns[opacity]) snprintf(err, errlen, "%s", why);
    return fns[opacity];
}

// The overlay's render pipeline: `first` (a vertex program, or a mesh program when `mesh`) with the coverage
// fragment program, the caller's two targets (coverage, wire depth) and blending, no depth. Built directly, never through binary archives or the Metal 4 compiler. `opacity`: the fragment
// program that reads the title's opacity.
static id<MTLRenderPipelineState> wire_overlay_pipeline_of(id<MTLFunction> first, int opacity, int mesh, u64 topology,
                                                           const u64 threads[3], const u64 colors[2], const u64 blends[2],
                                                           char *err, size_t errlen)
{
    id<MTLFunction> fragment = wire_overlay_fragment(opacity, err, errlen);
    if (!fragment) return nil;
    NSError *e = nil;
    id<MTLRenderPipelineState> pipeline = nil;
    void (^target)(MTLRenderPipelineColorAttachmentDescriptor *, int) = ^(MTLRenderPipelineColorAttachmentDescriptor *c, int i) {
        u64 blend = blends[i];
        c.pixelFormat = (MTLPixelFormat)colors[i];
        c.blendingEnabled = blend & 1;
        c.sourceRGBBlendFactor = (MTLBlendFactor)(blend >> 1 & 31);
        c.destinationRGBBlendFactor = (MTLBlendFactor)(blend >> 6 & 31);
        c.rgbBlendOperation = (MTLBlendOperation)(blend >> 11 & 7);
        c.sourceAlphaBlendFactor = (MTLBlendFactor)(blend >> 14 & 31);
        c.destinationAlphaBlendFactor = (MTLBlendFactor)(blend >> 19 & 31);
        c.alphaBlendOperation = (MTLBlendOperation)(blend >> 24 & 7);
        c.writeMask = (MTLColorWriteMask)(blend >> 27 & 15);
    };
    if (!mesh) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = first;
        d.fragmentFunction = fragment;
        for (int i = 0; i < 2; i++) target(d.colorAttachments[i], i);
        d.rasterSampleCount = 1;
        d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)topology;
        pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    } else {
        MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
        d.meshFunction = first;
        d.fragmentFunction = fragment;
        for (int i = 0; i < 2; i++) target(d.colorAttachments[i], i);
        d.rasterSampleCount = 1;
        u64 mx = threads[0], my = threads[1] ? threads[1] : 1, mz = threads[2] ? threads[2] : 1;
        u64 n = mx * my * mz;
        if (n) {
            d.maxTotalThreadsPerMeshThreadgroup = n;
            if ((n & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
            apply_mesh_req_tpg(d, mx, my, mz);
        }
        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e];
    }
    if (!pipeline) snprintf(err, errlen, "wire overlay pipeline: %s", e.localizedDescription.UTF8String ?: "?");
    return pipeline;
}

static id<MTLRenderPipelineState> wire_overlay_pipeline(id<MTLFunction> first, int mesh, u64 topology,
                                                        const u64 threads[3], const u64 colors[2], const u64 blends[2],
                                                        char *err, size_t errlen)
{
    id<MTLRenderPipelineState> p = wire_overlay_pipeline_of(first, 1, mesh, topology, threads, colors, blends, err, errlen);
    if (p) return p;
    fprintf(stderr, "hayt_metal: wire overlay without the title's opacity: %.200s\n", err);
    p = wire_overlay_pipeline_of(first, 0, mesh, topology, threads, colors, blends, err, errlen);
    if (p) err[0] = 0;
    return p;
}

// K_WIRE_RESOLVE: darkens the output toward the wire colour by the coverage. Output pixel p is at p + shift in
// the coverage (read bilinearly; 0 when it was drawn without the upscaler's jitter) and at (p + look + 0.5) * scale
// in the scene depth, which has the jitter, and whose nearest of the 4 texels around hides the wire (reversed: k a factor, else an
// absolute bias). Blending is in tone-mapped
// (Reinhard, v / (knee + v)) space so sub-pixel edges against bright linear HDR sky stay smooth after the
// title's tone mapping. The output is float, or RGB9E5 packed in R32Uint (MetalFX's).
static const char *WIRE_RESOLVE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Wires { atomic_uint groups; uint one[2]; atomic_uint count; uint2 at[131072]; };\n"
    "static_assert(sizeof(Wires) == 16 + 131072 * 8, \"as redstone.h says\");\n"
    "kernel void wires_begin(device uint *head [[buffer(1)]], uint i [[thread_position_in_grid]]) { head[i] = i == 1u || i == 2u ? 1u : 0u; }\n"
    "static inline void list_wire(device Wires &wires, uint2 p, float z) {\n"
    "    uint n = atomic_fetch_add_explicit(&wires.count, 1u, memory_order_relaxed);\n"
    "    if (n >= 131072u) return;\n"
    "    wires.at[n] = uint2(p.x | (p.y << 16u), as_type<uint>(z));\n"
    "    atomic_fetch_max_explicit(&wires.groups, n / 64u + 1u, memory_order_relaxed);\n"
    "}\n"
    "struct P { uint2 size; float gain; float k; packed_float3 color; uint reversed; float2 shift; float2 scale;\n"
    "    depth2d<float, access::read> depth; float2 look; float dark; float knee; float edge; };\n"
    "static inline float covered(texture2d<half, access::read> cov, texture2d<float, access::read> wire,\n"
    "    constant P &a, uint2 p, thread float *out_z) {\n"
    "    float2 q = float2(p) + a.shift, f = fract(q);\n"
    "    int2 b = int2(floor(q));\n"
    "    float c = 0.0f, near = 0.0f;\n"
    "    for (int i = 0; i < 4; i++) {\n"
    "        int2 o = int2(i & 1, i >> 1);\n"
    "        float2 n = select(1.0f - f, f, o != 0);\n"
    "        float w = n.x * n.y;\n"
    "        uint2 t = uint2(clamp(b + o, int2(0), int2(a.size) - 1));\n"
    "        float v = w > 0.0f ? float(cov.read(t).r) : 0.0f;\n"
    "        if (v > 0.0f) { c += w * v; near = max(near, wire.read(t).r); }\n"
    "    }\n"
    "    c = saturate(c * a.gain);\n"
    "    if (c <= 0.0f) return 0.0f;\n"
    "    float2 at = (float2(p) + a.look + 0.5f) * a.scale - 0.5f, part = fract(at);\n"
    "    int2 base = int2(floor(at));\n"
    "    int2 hi = int2(int(a.depth.get_width()) - 1, int(a.depth.get_height()) - 1);\n"
    "    float scene = a.reversed ? 0.0f : 1.0f, seen = 0.0f;\n"
    "    for (int i = 0; i < 4; i++) {\n"
    "        float d = a.depth.read(uint2(clamp(base + int2(i & 1, i >> 1), int2(0), hi)));\n"
    "        scene = a.reversed ? max(scene, d) : min(scene, d);\n"
    "        float2 n = select(1.0f - part, part, int2(i & 1, i >> 1) != 0);\n"
    "        if (!(a.reversed ? near * a.k < d : 1.0f - near > d + a.k)) seen += n.x * n.y;\n"
    "    }\n"
    "    if (a.edge > 0.0f) {\n"
    "        if (out_z) *out_z = a.reversed ? near : (1.0f - near);\n"
    "        return c * seen;\n"
    "    }\n"
    "    if (a.reversed ? near * a.k < scene : 1.0f - near > scene + a.k) return 0.0f;\n"
    "    if (out_z) *out_z = a.reversed ? near : (1.0f - near);\n"
    "    return c;\n"
    "}\n"
    "static inline float3 blend_wire(float3 v, float3 target, float dark, float knee, float c) {\n"
    "    float3 vt = max(v, float3(0.0f));\n"
    "    float3 d = min(v, dark > 0.0f ? min(target, vt * dark) : target);\n"
    "    float3 tv = vt / (knee + vt);\n"
    "    float3 td = max(d, float3(0.0f)) / (knee + max(d, float3(0.0f)));\n"
    "    float3 tm = mix(tv, min(tv, td), c);\n"
    "    return min(v, knee * tm / max(1.0f - tm, 1e-4f));\n"
    "}\n"
    "static inline float3 unpack_rgb9e5(uint v) {\n"
    "    float s = exp2(float(int(v >> 27u)) - 24.0f);\n"
    "    return float3(float(v & 511u), float((v >> 9u) & 511u), float((v >> 18u) & 511u)) * s;\n"
    "}\n"
    "static inline uint pack_rgb9e5(float3 v) {\n"
    "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
    "    float max_c = max(c.r, max(c.g, c.b));\n"
    "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
    "    float denom = exp2(float(exp_shared - 24));\n"
    "    int max_m = int(floor(max_c / denom + 0.5f));\n"
    "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
    "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
    "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
    "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
    "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
    "}\n"
    "kernel void wire_resolve(texture2d<half, access::read> cov [[texture(0)]],\n"
    "    texture2d<float, access::read_write> dst [[texture(1)]],\n"
    "    texture2d<float, access::read> wire [[texture(2)]], constant P &a [[buffer(0)]],\n"
    "    uint2 p [[thread_position_in_grid]]) {\n"
    "    if (any(p >= a.size)) return;\n"
    "    float c = covered(cov, wire, a, p, nullptr);\n"
    "    if (c <= 0.0f) return;\n"
    "    float4 v = dst.read(p);\n"
    "    v.rgb = blend_wire(v.rgb, float3(a.color), a.dark, a.knee, c);\n"
    "    dst.write(v, p);\n"
    "}\n"
    "kernel void wire_resolve_listed(texture2d<half, access::read> cov [[texture(0)]],\n"
    "    texture2d<float, access::read_write> dst [[texture(1)]],\n"
    "    texture2d<float, access::read> wire [[texture(2)]], constant P &a [[buffer(0)]],\n"
    "    device Wires &wires [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (any(p >= a.size)) return;\n"
    "    float z = 0.0f;\n"
    "    float c = covered(cov, wire, a, p, &z);\n"
    "    if (c <= 0.0f) return;\n"
    "    list_wire(wires, p, z);\n"
    "    float4 v = dst.read(p);\n"
    "    v.rgb = blend_wire(v.rgb, float3(a.color), a.dark, a.knee, c);\n"
    "    dst.write(v, p);\n"
    "}\n"
    "kernel void wire_resolve_rgb9e5(texture2d<half, access::read> cov [[texture(0)]],\n"
    "    texture2d<uint, access::read_write> dst [[texture(1)]],\n"
    "    texture2d<float, access::read> wire [[texture(2)]], constant P &a [[buffer(0)]],\n"
    "    uint2 p [[thread_position_in_grid]]) {\n"
    "    if (any(p >= a.size)) return;\n"
    "    float c = covered(cov, wire, a, p, nullptr);\n"
    "    if (c <= 0.0f) return;\n"
    "    float3 v = unpack_rgb9e5(dst.read(p).r);\n"
    "    v = blend_wire(v, float3(a.color), a.dark, a.knee, c);\n"
    "    dst.write(uint4(pack_rgb9e5(v), 0u, 0u, 0u), p);\n"
    "}\n"
    "kernel void wire_resolve_rgb9e5_listed(texture2d<half, access::read> cov [[texture(0)]],\n"
    "    texture2d<uint, access::read_write> dst [[texture(1)]],\n"
    "    texture2d<float, access::read> wire [[texture(2)]], constant P &a [[buffer(0)]],\n"
    "    device Wires &wires [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (any(p >= a.size)) return;\n"
    "    float z = 0.0f;\n"
    "    float c = covered(cov, wire, a, p, &z);\n"
    "    if (c <= 0.0f) return;\n"
    "    list_wire(wires, p, z);\n"
    "    float3 v = unpack_rgb9e5(dst.read(p).r);\n"
    "    v = blend_wire(v, float3(a.color), a.dark, a.knee, c);\n"
    "    dst.write(uint4(pack_rgb9e5(v), 0u, 0u, 0u), p);\n"
    "}\n";

struct wire_resolve_params { uint32_t size[2]; float gain, k; float color[3]; uint32_t reversed; float shift[2], scale[2]; u64 depth; float look[2]; float dark, knee, edge; };

// From K_WIRE_RESOLVE's operands `o`: coverage, wire depth and output textures, width | height << 32,
// gain | k, red | green, blue | reversed, shift, scale (float bits), the scene depth's resource id, look.
static struct wire_resolve_params wire_resolve_args(const u64 *o)
{
    struct wire_resolve_params wp = { .depth = o[9] };
    memcpy(wp.size, &o[3], 8);
    memcpy(&wp.gain, &o[4], 8);
    memcpy(wp.color, &o[5], 16);
    memcpy(wp.shift, &o[7], 16);
    memcpy(wp.look, &o[10], 8);
    // `HAYT_WIRE_OVERLAY_DARK=<0..1>` (0.2): a wire is at most this part as bright as what is behind it. The wire colour alone is
    // no darker than a sky at dawn or by night, and the wires were gone there. 0: the wire colour alone, as before.
    static float dark = -1.0f;
    if (dark < 0.0f) {
        const char *e = getenv("HAYT_WIRE_OVERLAY_DARK");
        float v = e && e[0] ? strtof(e, NULL) : 0.2f;
        dark = v >= 0.0f && v <= 1.0f ? v : 0.2f;
    }
    wp.dark = dark;
    // `HAYT_WIRE_OVERLAY_KNEE=<0.05..64>` (1; 4 on Apple family 9), HDR only: v / (knee + v) is the curve a wire is
    // blended in. HDR shows a bright sky far brighter than 1, so with 1 a wire thinner than a pixel came out much too dark.
    static float knee = -1.0f;
    if (knee < 0.0f) {
        const char *e = getenv("HAYT_WIRE_OVERLAY_KNEE");
        float v = e && e[0] ? strtof(e, NULL) : 1.0f;
        knee = v >= 0.05f && v <= 64.0f ? v : 1.0f;
    }
    wp.knee = hdr_headroom() > 0.0 ? knee : 1.0f;
    // `HAYT_WIRE_OVERLAY_EDGE=1` (0; 1 on Apple families 9 and 10): beside a leaf or a trunk a wire is hidden by the part
    // of the 4 depth pixels around that are in front of it, not in full by any one of them, which left gaps there.
    static int edge = -1;
    if (edge < 0) {
        const char *e = getenv("HAYT_WIRE_OVERLAY_EDGE");
        edge = e && e[0] && strcmp(e, "0");
    }
    wp.edge = edge ? 1.0f : 0.0f;
    return wp;
}

enum { WIRES_BEGIN = 4 };
static id<MTLComputePipelineState> wire_resolve_program(int which)
{
    static id<MTLComputePipelineState> pipelines[5];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(WIRE_RESOLVE_SOURCE) options:nil error:&e];
        NSString *names[5] = { @"wire_resolve", @"wire_resolve_rgb9e5", @"wire_resolve_listed", @"wire_resolve_rgb9e5_listed", @"wires_begin" };
        for (int i = 0; i < 5; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&e];
            if (!pipelines[i]) fprintf(stderr, "hayt_metal: wire overlay resolve (%s): %s\n",
                names[i].UTF8String, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[which];
}

static id<MTLComputePipelineState> wire_resolve_pipeline_of(int packed, int listed)
{
    return wire_resolve_program((packed ? 1 : 0) | (listed ? 2 : 0));
}

static id<MTLComputePipelineState> wire_resolve_pipeline(int packed)
{
    return wire_resolve_pipeline_of(packed, 0);
}

// Encodes K_WIRE_RESOLVE's operands `o` on `compute`; 1 when dispatched.
// When `wires` is non-nil, every visible wire pixel (x|y<<16, raw title depth) is listed for AMD Redstone.
static int wire_resolve_listed(id<MTLComputeCommandEncoder> compute, id<MTLTexture> cov, id<MTLTexture> wire,
                               id<MTLTexture> dst, const u64 *o, id<MTLBuffer> wires)
{
    if (!cov || !wire || !dst) return 0;
    id<MTLComputePipelineState> begin = wires ? wire_resolve_program(WIRES_BEGIN) : nil;
    id<MTLComputePipelineState> pipeline = wire_resolve_pipeline_of(dst.pixelFormat == MTLPixelFormatR32Uint, begin != nil);
    if (!pipeline) return 0;
    if (begin) {
        [compute setComputePipelineState:begin];
        [compute setBuffer:wires offset:0 atIndex:1];
        [compute dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    struct wire_resolve_params wp = wire_resolve_args(o);
    [compute setComputePipelineState:pipeline];
    [compute setTexture:cov atIndex:0];
    [compute setTexture:dst atIndex:1];
    [compute setTexture:wire atIndex:2];
    [compute setBytes:&wp length:sizeof(wp) atIndex:0];
    if (begin) [compute setBuffer:wires offset:0 atIndex:1];
    [compute dispatchThreadgroups:MTLSizeMake((wp.size[0] + 7) / 8, (wp.size[1] + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [compute memoryBarrierWithScope:begin ? (MTLBarrierScopeTextures | MTLBarrierScopeBuffers) : MTLBarrierScopeTextures];
    return 1;
}

static int wire_resolve(id<MTLComputeCommandEncoder> compute, id<MTLTexture> cov, id<MTLTexture> wire, id<MTLTexture> dst, const u64 *o)
{
    return wire_resolve_listed(compute, cov, wire, dst, o, nil);
}
