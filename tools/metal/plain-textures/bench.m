// Plain against losslessly compressed private textures (tools/bench/plain-textures.sh).
//
// Each row has five textures that differ only in how they are made:
//   C  compressed: shader read (and write), Metal's default storage
//   C2 the same again (the A/A control: what noise alone shows)
//   P  plain: allowGPUOptimizedContents = NO, as the bridge's rule sets it
//   V  C with MTLTextureUsagePixelFormatView, which the runtime gives its textures
//   VP P with it
// Their command buffers are taken in turn, the order reversed every other round, one at a time, and timed by the
// GPU's own timestamps. Ratios are the median of the per-round ratios; [..] is their interquartile range.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>

static NSString *const kSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constant uint kNoisy [[function_constant(0)]];\n"
"static uint mix32(uint v) { v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; return v ^ (v >> 16); }\n"
"static float4 colour(uint3 p, uint3 size, uint salt) {\n"
"    if (kNoisy) { uint h = mix32(p.x + 4099u * p.y + 16777259u * p.z + salt);\n"
"        return float4(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u, h >> 24) / 255.0; }\n"
"    float3 u = (float3(p) + 0.5) / float3(size);\n"
"    return float4(u.x, u.y, 0.5 * (u.x + u.z), 1.0);\n"
"}\n"
"static uint4 word(uint3 p, uint3 size, uint salt) {\n"
"    return uint4(kNoisy ? mix32(p.x + 4099u * p.y + 16777259u * p.z + salt) : p.x / 16u + p.y / 16u * 256u + p.z);\n"
"}\n"
"// A texel of each 8x8 (x4) block, the blocks in a scattered order, no two threads on one texel.\n"
"static uint3 scattered(uint i, uint3 size, uint salt) {\n"
"    uint3 block = uint3(8u, 8u, size.z > 1u ? 4u : 1u), n = size / block;\n"
"    uint at = uint((ulong(i) * 7919ul + salt) % ulong(n.x * n.y * n.z));\n"
"    uint h = mix32(at + salt * 31u);\n"
"    return uint3(at % n.x, at / n.x % n.y, at / (n.x * n.y)) * block + uint3(h, h >> 8, h >> 16) % block;\n"
"}\n"
"#define KERNELS(DIM, T, VALUE, POS, AT, STEP) \\\n"
"kernel void fill##DIM##T(texture##DIM<T, access::write> t [[texture(0)]], constant uint &salt [[buffer(0)]], \\\n"
"                        POS g [[thread_position_in_grid]]) { \\\n"
"    uint3 size = SIZE##DIM(t), p = AT(g); t.write(VALUE(p, size, salt), g); } \\\n"
"kernel void poke##DIM##T(texture##DIM<T, access::write> t [[texture(0)]], constant uint &salt [[buffer(0)]], \\\n"
"                        uint i [[thread_position_in_grid]]) { \\\n"
"    uint3 size = SIZE##DIM(t), p = scattered(i, size, salt); t.write(VALUE(p, size, salt), STEP(p)); } \\\n"
"kernel void bump##DIM##T(texture##DIM<T, access::read_write> t [[texture(0)]], constant uint &salt [[buffer(0)]], \\\n"
"                        uint i [[thread_position_in_grid]]) { \\\n"
"    uint3 size = SIZE##DIM(t), p = scattered(i, size, salt); auto v = t.read(STEP(p)); \\\n"
"    t.write(v + VALUE(p, size, salt) / 4, STEP(p)); }\n"
"#define SIZE2d(t) uint3(t.get_width(), t.get_height(), 1u)\n"
"#define SIZE3d(t) uint3(t.get_width(), t.get_height(), t.get_depth())\n"
"#define AT2(g) uint3(g, 0u)\n"
"#define AT3(g) (g)\n"
"#define XY(p) ((p).xy)\n"
"#define XYZ(p) (p)\n"
"KERNELS(2d, float, colour, uint2, AT2, XY)\n"
"KERNELS(3d, float, colour, uint3, AT3, XYZ)\n"
"KERNELS(2d, uint, word, uint2, AT2, XY)\n"
"// Post-processing: a 2560x1440 pass, five filtered taps a pixel, in order.\n"
"kernel void filter2d(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
"    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
"    float2 px = 1.0 / float2(t.get_width(), t.get_height()), u = (float2(g) + 0.5) * px;\n"
"    float4 v = t.sample(s, u, level(0)) + t.sample(s, u + px * float2(1.5, 0.5), level(0)) + t.sample(s, u - px * float2(1.5, 0.5), level(0))\n"
"             + t.sample(s, u + px * float2(-0.5, 1.5), level(0)) + t.sample(s, u - px * float2(-0.5, 1.5), level(0));\n"
"    if (v.x == -12345.0) out[0] = v;\n"
"}\n"
"kernel void load2d(texture2d<uint> t [[texture(0)]], device float4 *out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
"    uint4 v = t.read(g) + t.read(min(g + uint2(1, 0), uint2(t.get_width(), t.get_height()) - 1u));\n"
"    if (v.x == 0x12345u && v.y == 7u) out[0] = float4(v);\n"
"}\n"
"// Fog or light grid: a screen pass marching eight filtered steps down the volume, neighbours together.\n"
"kernel void march3d(texture3d<float> t [[texture(0)]], device float4 *out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
"    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
"    float2 u = (float2(g) + 0.5) / float2(1280.0, 720.0);\n"
"    float4 v = 0;\n"
"    for (int k = 0; k < 8; ++k) v += t.sample(s, float3(u, (k + 0.5) / 8.0), level(0));\n"
"    if (v.x == -12345.0) out[0] = v;\n"
"}\n"
"// Incoherent: every thread samples somewhere else.\n"
"kernel void stray3d(texture3d<float> t [[texture(0)]], device float4 *out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
"    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
"    float4 v = 0;\n"
"    for (uint k = 0; k < 4; ++k) { uint h = mix32(g.x + 2048u * g.y + k * 4194319u);\n"
"        v += t.sample(s, float3(h & 1023u, (h >> 10) & 1023u, (h >> 20) & 1023u) / 1023.0, level(0)); }\n"
"    if (v.x == -12345.0) out[0] = v;\n"
"}\n";

enum { C, C2, P, V, VP, VARIANTS };
enum { FILL, SAMPLE, SCATTER, UPLOAD, STRAY };
static const char *const kWork[] = { "write all", "sample", "scatter", "upload", "sample" };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
static id<MTLBuffer> sink;
static int reps = 31, failures;
static double target_ms = 7.0;

static id<MTLComputePipelineState> pipeline(NSString *name, int noisy)
{
    NSString *key = [NSString stringWithFormat:@"%@.%d", name, noisy];
    if (pipelines[key]) return pipelines[key];
    static id<MTLLibrary> lib;
    NSError *error = nil;
    if (!lib) lib = [device newLibraryWithSource:kSource options:nil error:&error];
    if (!lib) { fprintf(stderr, "shaders: %s\n", error.localizedDescription.UTF8String); exit(1); }
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    uint32_t n = noisy;
    [values setConstantValue:&n type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> f = [lib newFunctionWithName:name constantValues:values error:&error];
    id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p) { fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String); exit(1); }
    return pipelines[key] = p;
}

struct shape { const char *name; MTLPixelFormat format; int bytes; NSUInteger w, h, d; };

static MTLTextureDescriptor *describe(const struct shape *s, int written, int variant)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.textureType = s->d > 1 ? MTLTextureType3D : MTLTextureType2D;
    d.pixelFormat = s->format;
    d.width = s->w;
    d.height = s->h;
    d.depth = s->d;
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | (written ? MTLTextureUsageShaderWrite : 0);
    if (variant == V || variant == VP) d.usage |= MTLTextureUsagePixelFormatView;
    if (variant == P || variant == VP) d.allowGPUOptimizedContents = NO;
    return d;
}

static void blit(id<MTLCommandBuffer> cb, const struct shape *s, id<MTLTexture> t, id<MTLBuffer> b, int into)
{
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    NSUInteger row = s->w * s->bytes, image = row * s->h;
    if (into)
        [e copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:MTLSizeMake(s->w, s->h, s->d)
                toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    else
        [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(s->w, s->h, s->d)
                  toBuffer:b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:image];
    [e endEncoding];
}

static void run(id<MTLCommandBuffer> cb)
{
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

// `times` rounds of one piece of work on `t`, in one command buffer; its GPU time in ms.
static double timed(const struct shape *s, int work, int noisy, id<MTLTexture> t, id<MTLBuffer> src, int times)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (work == UPLOAD) {
        for (int i = 0; i < times; i++) blit(cb, s, t, src, 1);
    } else {
        NSString *dim = s->d > 1 ? @"3d" : @"2d", *type = s->format == MTLPixelFormatR32Uint ? @"uint" : @"float", *name;
        MTLSize grid = MTLSizeMake(s->w, s->h, s->d);
        if (work == FILL) name = [NSString stringWithFormat:@"fill%@%@", dim, type];
        else if (work == SCATTER) {
            // Read and written back where the format allows it; RG11B10Float is only written.
            name = [NSString stringWithFormat:@"%@%@%@", s->format == MTLPixelFormatRG11B10Float ? @"poke" : @"bump", dim, type];
            grid = MTLSizeMake(s->w / 8 * (s->h / 8) * (s->d > 1 ? s->d / 4 : 1), 1, 1);
        } else {
            name = work == STRAY ? @"stray3d" : s->d > 1 ? @"march3d" : s->format == MTLPixelFormatR32Uint ? @"load2d" : @"filter2d";
            grid = s->d > 1 ? MTLSizeMake(1280, 720, 1) : grid;
        }
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipeline(name, noisy)];
        [e setTexture:t atIndex:0];
        [e setBuffer:sink offset:0 atIndex:1];
        for (int i = 0; i < times; i++) {
            uint32_t salt = i + 1;
            [e setBytes:&salt length:sizeof salt atIndex:0];
            [e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(grid.height > 1 ? 8 : 64, grid.height > 1 ? 8 : 1, 1)];
        }
        [e endEncoding];
    }
    run(cb);
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double quantile(const double *v, int n, double q)
{
    double sorted[512], at = q * (n - 1);
    int i = (int)at;
    memcpy(sorted, v, n * sizeof *v);
    qsort(sorted, n, sizeof *sorted, by_value);
    return i + 1 < n ? sorted[i] + (at - i) * (sorted[i + 1] - sorted[i]) : sorted[i];
}

static void ratio(const double *of, const double *to, char *out, size_t size)
{
    double r[512];
    for (int i = 0; i < reps; i++) r[i] = of[i] / to[i];
    snprintf(out, size, "%.3f [%.3f-%.3f]", quantile(r, reps, 0.5), quantile(r, reps, 0.25), quantile(r, reps, 0.75));
}

static void row(int kind, const struct shape *s, int work, int noisy)
{
    @autoreleasepool {
        int written = work == FILL || work == SCATTER || (work == SAMPLE && kind != 2);
        NSUInteger bytes = s->w * s->h * s->d * s->bytes;
        id<MTLBuffer> src = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        // Source texels: a pattern of small integers read as whatever the format is, or noise.
        uint32_t *words = src.contents, state = 2463534242u;
        for (NSUInteger i = 0; i < bytes / 4; i++) {
            state ^= state << 13, state ^= state >> 17, state ^= state << 5;
            // 0x3800 is one half as a 16-bit float: clear of NaNs in the float formats when noisy.
            words[i] = noisy ? state & 0x3bff3bffu : 0x38003800u + (uint32_t)((i * s->bytes / 4 % s->w) / 32) * 0x00010001u;
        }
        id<MTLTexture> t[VARIANTS];
        MTLSizeAndAlign size[VARIANTS];
        for (int v = 0; v < VARIANTS; v++) {
            MTLTextureDescriptor *d = describe(s, written, v);
            size[v] = [device heapTextureSizeAndAlignWithDescriptor:d];
            t[v] = [device newTextureWithDescriptor:d];
            if (!t[v]) { fprintf(stderr, "no texture: %s\n", s->name); exit(1); }
            if (written) timed(s, FILL, noisy, t[v], nil, 1);
            else timed(s, UPLOAD, noisy, t[v], src, 1);
        }
        // Enough rounds in a command buffer that C takes about target_ms.
        double once = 0;
        for (int i = 0; i < 3; i++) once = timed(s, work, noisy, t[C], src, 4) / 4;
        int times = (int)ceil(target_ms / (once > 0.001 ? once : 0.001));
        times = times > 512 ? 512 : times;
        static double ms[VARIANTS][512];
        for (int v = 0; v < VARIANTS; v++) timed(s, work, noisy, t[v], src, times);
        for (int r = 0; r < reps; r++)
            for (int k = 0; k < VARIANTS; k++) {
                int v = r & 1 ? VARIANTS - 1 - k : k;
                // The warm-up above leaves the GPU's clock up; command buffers follow one another at once.
                ms[v][r] = timed(s, work, noisy, t[v], src, times);
            }
        // Each texture written afresh by the same work (calibration gave C more rounds than the others), then read back.
        int equal = 1;
        id<MTLBuffer> first = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> other = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        for (int v = 0; v < VARIANTS; v++) {
            if (written) timed(s, FILL, noisy, t[v], nil, 1);
            if (work == SCATTER) timed(s, SCATTER, noisy, t[v], nil, 3);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            blit(cb, s, t[v], v ? other : first, 0);
            run(cb);
            if (v && memcmp(first.contents, other.contents, bytes)) equal = 0;
        }
        if (!written && memcmp(first.contents, src.contents, bytes)) equal = 0;
        failures += !equal;
        char plain[32], control[32], viewed[32];
        ratio(ms[P], ms[C], plain, sizeof plain);
        ratio(ms[C2], ms[C], control, sizeof control);
        ratio(ms[VP], ms[V], viewed, sizeof viewed);
        double median = quantile(ms[C], reps, 0.5);
        printf("%d %-22s %-9s %-6s %7.3f %5.1f%%  %-21s %-21s %-21s %6.2f %6.2f %6.2f %6.2f  %s\n", kind, s->name, kWork[work],
               noisy ? "noisy" : "smooth", median / times, 100 * (quantile(ms[C], reps, 0.75) - quantile(ms[C], reps, 0.25)) / median,
               plain, control, viewed, size[C].size / 1048576.0, size[P].size / 1048576.0, size[V].size / 1048576.0,
               size[VP].size / 1048576.0, equal ? "equal" : "DIFFER");
        fflush(stdout);
    }
}

int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "no Metal device\n"); return 1; }
        queue = [device newCommandQueue];
        pipelines = [NSMutableDictionary new];
        sink = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        const char *e;
        if ((e = getenv("QUICK")) && !strcmp(e, "1")) reps = 3, target_ms = 0.5;
        if ((e = getenv("REPS"))) reps = atoi(e);
        if ((e = getenv("TARGET_MS"))) target_ms = atof(e);
        reps = reps < 1 ? 1 : reps > 512 ? 512 : reps;
        int family = 0;
        for (int f = 1011; f >= 1001 && !family; --f)
            if ([device supportsFamily:(MTLGPUFamily)f]) family = f;
        printf("%s, Apple GPU family %d, %d rounds of about %.1f ms each%s\n", device.name.UTF8String, family - 1000, reps,
               target_ms, family < 1010 ? " (the rule applies from family 10 on only)" : "");
        printf("kind: 1 compute-written 3D, 2 read-only 3D, 4 compute-written 2D. ms: one round on C. Ratios of GPU time: "
               "above 1 the first is slower.\nMB: what a heap takes for C, P, V, VP; equal C and P means no compression there.\n\n");
        printf("k %-22s %-9s %-6s %7s %6s  %-21s %-21s %-21s %6s %6s %6s %6s  texels\n", "texture", "work", "data", "C ms", "iqr",
               "P/C", "C2/C (A/A)", "VP/V (with view)", "MB C", "MB P", "MB V", "MB VP");
        const struct shape flat[] = {
            { "RGBA16F 2560x1440", MTLPixelFormatRGBA16Float, 8, 2560, 1440, 1 },
            { "RG11B10F 2560x1440", MTLPixelFormatRG11B10Float, 4, 2560, 1440, 1 },
            { "RGBA8 2560x1440", MTLPixelFormatRGBA8Unorm, 4, 2560, 1440, 1 },
            { "R32U 2560x1440", MTLPixelFormatR32Uint, 4, 2560, 1440, 1 },
        };
        const struct shape volume[] = {
            { "RGBA16F 160x90x64", MTLPixelFormatRGBA16Float, 8, 160, 90, 64 },
            { "RGBA16F 160x90x128", MTLPixelFormatRGBA16Float, 8, 160, 90, 128 },
            { "RG11B10F 160x90x64", MTLPixelFormatRG11B10Float, 4, 160, 90, 64 },
            { "R16F 160x90x128", MTLPixelFormatR16Float, 2, 160, 90, 128 },
        };
        const struct shape fixed[] = {
            { "RGBA16F 128x128x128", MTLPixelFormatRGBA16Float, 8, 128, 128, 128 },
            { "RGBA8 128x128x128", MTLPixelFormatRGBA8Unorm, 4, 128, 128, 128 },
            { "R8 128x128x128", MTLPixelFormatR8Unorm, 1, 128, 128, 128 },
        };
        for (int noisy = 0; noisy < 2; noisy++)
            for (int i = 0; i < 4; i++)
                for (int work = FILL; work <= SCATTER; work++) row(1, &volume[i], work, noisy);
        for (int noisy = 0; noisy < 2; noisy++)
            for (int i = 0; i < 3; i++) {
                row(2, &fixed[i], UPLOAD, noisy);
                row(2, &fixed[i], STRAY, noisy);
            }
        for (int noisy = 0; noisy < 2; noisy++)
            for (int i = 0; i < 4; i++)
                for (int work = FILL; work <= SCATTER; work++) row(4, &flat[i], work, noisy);
        printf("\n%s\n", failures ? "TEXELS DIFFER between variants: the times above do not compare like with like"
                                  : "texels equal across the variants in every row");
    }
    return failures != 0;
}
