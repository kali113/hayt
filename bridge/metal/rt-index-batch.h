// Metal 4 index decode batching (HAYT_METAL_RT_INDEX_BATCH).
// Groups up to 64 consecutive compatible K_RT_DECODE (plain 16-bit, plain
// 32-bit, or packed format-53) commands writing disjoint ranges of the same
// destination buffer into one compute dispatch, keeping one threadgroup per
// geometry and supporting 64-bit source offsets inside canonical buffers.
#include "env-switch.h"
#ifndef HAYT_RT_INDEX_BATCH_H
#define HAYT_RT_INDEX_BATCH_H
#include <stdint.h>
#include <string.h>

static inline int rt_index_batch_requested(const char *value)
{
    return !value || !strcmp(value, "1");
}

// A thread writes 12 bytes: either one 32-bit triangle or two 16-bit/packed ones.
// Keep one descriptor per geometry, even when a group needs several rounds.
enum { RT_INDEX_JOBS = 64, RT_INDEX_TRIANGLES = 1024, RT_INDEX_PACKED_TRIANGLES = 2048 };
typedef struct { uint64_t base, bytes; } RTIndexBuffer;
typedef struct { uint64_t address; uint32_t dst, count, upper, extra; } RTIndexTile;
_Static_assert(sizeof(RTIndexTile) == 24, "Metal index tile stride");
typedef struct { unsigned jobs, groups, width; uint64_t end; } RTIndexPlan;

static inline RTIndexPlan rt_index_plan(const uint64_t *w, uint64_t words, RTIndexBuffer dst,
    RTIndexTile *tiles, RTIndexBuffer (*resolve)(uint64_t))
{
    RTIndexPlan p = {0};
    if (words < 20 || (w[1] != 0 && w[1] != 2 && w[1] != 3) || !w[4] || !dst.base ||
        (dst.base & 3) || dst.bytes > UINT64_MAX - dst.base) return p;
    const uint64_t *first = w;
    const unsigned packed = (w[1] == 0);
    const unsigned pair = (w[1] == 0 || w[1] == 2);
    const unsigned max_tris = packed ? RT_INDEX_PACKED_TRIANGLES : RT_INDEX_TRIANGLES;
    const uint64_t src_align = (w[1] == 2) ? 2ull : 4ull;
    uint64_t handle = 0;
    RTIndexBuffer src = {0};
    unsigned sum = 0, peak = 0;
    while (words >= 10 && p.jobs < RT_INDEX_JOBS) {
        if (w[0] != (32u | (10u << 16)) || w[1] != first[1] || w[4] != first[4] ||
            !w[2] || w[2] == w[4] || w[2] == w[9] || w[4] == w[9] ||
            (packed ? (w[7] > 1) : (w[7] != 0)) ||
            !w[6] || w[6] > max_tris || w[8] > UINT32_MAX ||
            w[5] > UINT32_MAX || (w[3] % src_align) || (w[5] % 4) || w[5] < p.end) break;
        unsigned n = (unsigned)w[6], units = (n + pair) >> pair;
        if (handle != w[2]) {
            handle = w[2];
            src = resolve(handle);
            if (!src.base || (src.base & 3) || src.bytes > UINT64_MAX - src.base ||
                (src.base < dst.base + dst.bytes && dst.base < src.base + src.bytes)) break;
        }
        if (w[3] >= src.bytes) break;
        uint32_t extra = 0;
        if (packed) {
            uint64_t rem_words = (src.bytes - w[3]) >> 2;
            uint32_t lim = rem_words > 0x3fffffffull ? 0x3fffffffu : (uint32_t)rem_words;
            extra = lim | (w[7] ? (1u << 31) : 0u);
        } else {
            // Match the scalar decoder's whole-word reads and padded final pair.
            uint64_t span = (12ull >> pair) * (uint64_t)n;
            if (span > src.bytes - w[3]) break;
            uint64_t read_end = w[3] + span;
            if (read_end > UINT64_MAX - 3ull || ((read_end + 3ull) & ~3ull) > src.bytes) break;
        }
        uint64_t end = w[5] + 12ull * units;
        if (end > dst.bytes || end > UINT32_MAX) break;
        // An inclusive upper bound also handles most == 0 (wraps to UINT32_MAX: no clamp).
        tiles[p.jobs++] = (RTIndexTile){src.base + w[3], (uint32_t)w[5], n, (uint32_t)w[8] - 1u, extra};
        p.end = end;
        sum += units;
        if (units > peak) peak = units;
        w += 10;
        words -= 10;
    }
    if (p.jobs < 2) return (RTIndexPlan){0};

    p.groups = p.jobs;
    // Round the mean work up to a SIMD group. A single long geometry may need
    // several rounds without widening every short one to its size.
    unsigned target = 1 + (sum - 1) / p.jobs;
    if (target < (peak + 3) / 4) target = (peak + 3) / 4;
    unsigned width = (target + 31) & ~31u;
    p.width = width > 256 ? 256 : width;
    return p;
}

#ifdef __OBJC__
// mode: 0 = plain 16-bit (pass 2), 1 = plain 32-bit (pass 3), 2 = packed format 53 (pass 0).
static id<MTLComputePipelineState> rt_index_pipeline(id<MTLDevice> gpu, unsigned mode)
{
    static dispatch_once_t once[3];
    static id<MTLComputePipelineState> made[3];
    if (mode >= 3) return nil;
    dispatch_once(&once[mode], ^{
        // Only the missing second triangle of this geometry is padded.
        NSString *source =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct Tile { ulong address; uint dst, count, upper, extra; };\n"
            @"#if MODE == 2\n"
            @"static inline uint pword(const device uint *src, uint limit, uint byte) {\n"
            @"    uint i = byte >> 2;\n"
            @"    return i < limit ? src[i] : 0u;\n"
            @"}\n"
            @"static inline uint pu16at(const device uint *src, uint limit, uint o) {\n"
            @"    uint i = o >> 2;\n"
            @"    uint w = i < limit ? src[i] : 0u;\n"
            @"    return (w >> ((o & 2u) * 8u)) & 0xFFFFu;\n"
            @"}\n"
            @"static uint3 packed_corners(const device uint *src, uint limit, bool swap, uint count, uint upper,\n"
            @"    uint tri_idx, uint first, uint words, uint at, device atomic_uint *diag) {\n"
            @"    if (tri_idx >= count || tri_idx >= words) return uint3(0u);\n"
            @"    uint tri = pword(src, limit, first + 4u * tri_idx);\n"
            @"    uint rec = 12u + 16u * (tri >> 21);\n"
            @"    uint base = (((pword(src, limit, rec) >> 14) & 1u) << 16) | (pword(src, limit, rec + 4u) & 0xFFFFu);\n"
            @"    uint c0 = tri & 0x7Fu, c1 = (tri >> 7) & 0x7Fu, c2 = (tri >> 14) & 0x7Fu;\n"
            @"    if (swap) { uint c = c0; c0 = c2; c2 = c; }\n"
            @"    uint3 i = uint3(pu16at(src, limit, at + 2u * (base + c0)),\n"
            @"                    pu16at(src, limit, at + 2u * (base + c1)),\n"
            @"                    pu16at(src, limit, at + 2u * (base + c2)));\n"
            @"    if (any(i > uint3(upper))) {\n"
            @"        atomic_fetch_add_explicit(diag + 3, 1u, memory_order_relaxed);\n"
            @"        return uint3(0u);\n"
            @"    }\n"
            @"    return i;\n"
            @"}\n"
            @"#endif\n"
            @"kernel void rt_index_batch(device uchar *out [[buffer(1)]], constant Tile *tiles [[buffer(2)]],\n"
            @"    device atomic_uint *diag [[buffer(3)]], uint j [[threadgroup_position_in_grid]],\n"
            @"    uint t [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {\n"
            @"    Tile a = tiles[j];\n"
            @"    device packed_uint3 *dst = (device packed_uint3 *)(out + a.dst);\n"
            @"#if MODE == 1\n"
            @"    for (; t < a.count; t += width) {\n"
            @"        uint3 v = uint3(((const device packed_uint3 *)a.address)[t]);\n"
            @"        if (any(v > uint3(a.upper))) {\n"
            @"            atomic_fetch_add_explicit(diag+1, 1u, memory_order_relaxed); v = 0;\n"
            @"        }\n"
            @"        dst[t] = packed_uint3(v);\n"
            @"    }\n"
            @"#elif MODE == 2\n"
            @"    const device uint *src = (const device uint *)a.address;\n"
            @"    uint limit = a.extra & 0x3fffffffu;\n"
            @"    bool swap = (a.extra >> 31) != 0u;\n"
            @"    uint blocks = pword(src, limit, 0u) & 0x1FFFFu;\n"
            @"    uint words = pword(src, limit, 4u);\n"
            @"    uint first = 12u + 16u * blocks;\n"
            @"    uint at = first + 4u * words;\n"
            @"    for (; 2u * t < a.count; t += width) {\n"
            @"        uint3 x = packed_corners(src, limit, swap, a.count, a.upper, 2u * t, first, words, at, diag);\n"
            @"        uint3 y = packed_corners(src, limit, swap, a.count, a.upper, 2u * t + 1u, first, words, at, diag);\n"
            @"        dst[t] = packed_uint3(x.x | (x.y << 16), x.z | (y.x << 16), y.y | (y.z << 16));\n"
            @"    }\n"
            @"#else\n"
            @"    for (; 2*t < a.count; t += width) {\n"
            @"        const device packed_ushort3 *src = (const device packed_ushort3 *)a.address;\n"
            @"        uint3 x = uint3(src[2*t]), y = 0;\n"
            @"        if (2*t+1 < a.count) y = uint3(src[2*t+1]);\n"
            @"        bool badX = any(x > uint3(a.upper)), badY = any(y > uint3(a.upper));\n"
            @"        if (badX || badY) {\n"
            @"            atomic_fetch_add_explicit(diag, uint(badX)+uint(badY), memory_order_relaxed);\n"
            @"            if (badX) x = 0;\n"
            @"            if (badY) y = 0;\n"
            @"        }\n"
            @"        dst[t] = packed_uint3(x.x | x.y << 16, x.z | y.x << 16, y.y | y.z << 16);\n"
            @"    }\n"
            @"#endif\n"
            @"}\n";
        NSError *error = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.preprocessorMacros = @{@"MODE": @(mode)};
        id<MTLLibrary> lib = [gpu newLibraryWithSource:source options:opts error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"rt_index_batch"];
        id<MTLComputePipelineState> p = fn ? [gpu newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 256) made[mode] = p;
        else fprintf(stderr, "hayt_metal: index batching unavailable (mode=%u): %s\n", mode,
                     error.localizedDescription.UTF8String ?: "unsupported group size");
    });
    return made[mode];
}

#ifdef HAYT_HAVE_RT_DIAG
_Static_assert(K_RT_DECODE == 32, "RT index batch opcode");

static int rt_index_enabled(void)
{
    static int enabled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("HAYT_METAL_RT_INDEX_BATCH");
        enabled = rt_index_batch_requested(v) && device.hasUnifiedMemory && device.supportsRaytracing &&
            !hayt_env_on("HAYT_METAL_CAPTURE") && !getenv("MTL_CAPTURE_ENABLED");
    });
    return enabled;
}

static inline RTIndexBuffer rt_index_dst_buffer(uint64_t handle)
{
    __unsafe_unretained id<MTLBuffer> b = OBJ(handle);
    __unsafe_unretained id<MTLHeap> heap = b.heap;
    // The bridge's automatic heap may hold several independent live buffers.
    if (heap && (heap.type != MTLHeapTypeAutomatic || b.isAliasable)) return (RTIndexBuffer){0};
    return (RTIndexBuffer){b.gpuAddress, b.length};
}

static inline RTIndexBuffer rt_index_src_buffer(uint64_t handle)
{
    __unsafe_unretained id<MTLBuffer> b = OBJ(handle);
    __unsafe_unretained id<MTLHeap> heap = b.heap;
    // Read-only source buffers may live on a HAYT_DIRECT_TEXTURES placement slab
    // (one whole buffer per slab at offset 0; Metal reports isAliasable=YES on placement heaps).
    if (heap) {
        if (heap.type == MTLHeapTypePlacement && [heap.label isEqualToString:@"direct textures"]
            && b.heapOffset == 0 && b.length == heap.size) {
            return (RTIndexBuffer){b.gpuAddress, b.length};
        }
        if (heap.type != MTLHeapTypeAutomatic || b.isAliasable) return (RTIndexBuffer){0};
    }
    return (RTIndexBuffer){b.gpuAddress, b.length};
}

static __attribute__((noinline)) RTIndexPlan rt_index_batch(const uint64_t *w, uint64_t words,
    uint8_t *ptr, uint64_t gpu, size_t cap, size_t *used, uint64_t *table, id<MTLComputePipelineState> *pipeline,
    unsigned *blocked)
{
    RTIndexTile tiles[RT_INDEX_JOBS];
    if (!ptr || !gpu || cap > UINT64_MAX - gpu || *used > cap || cap - *used < 48)
        return (RTIndexPlan){0};
    RTIndexPlan p = rt_index_plan(w, words, rt_index_dst_buffer(w[4]), tiles, rt_index_src_buffer);
    if (!p.jobs) return p;
    size_t bytes = p.groups * sizeof(*tiles);
    // Stay in this submission's upload buffer; never allocate a spill for batching.
    if (((bytes + 15) & ~(size_t)15) > cap - *used) {
        *blocked |= 1u << w[1];
        return (RTIndexPlan){0};
    }
    unsigned mode = (w[1] == 0) ? 2u : (unsigned)(w[1] - 2);
    id<MTLComputePipelineState> ps = rt_index_pipeline(device, mode);
    if (!ps) {
        *blocked |= 1u << w[1];
        return (RTIndexPlan){0};
    }
    *table = mtl4_tlab_push(ptr, gpu, cap, used, tiles, bytes, NULL, NULL);
    *pipeline = ps;
    return p;
}
#endif
#endif
#endif
