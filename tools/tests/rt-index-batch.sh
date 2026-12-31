#!/bin/sh
# Run the RT index decode batch planner anywhere.
# On macOS, pass --metal to verify all three index modes on the GPU, or --bench for offscreen GPU/CPU timing.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
mode="${1:-}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-index.XXXXXX")"
trap 'rm -f "$tmp/check.c" "$tmp/check.m" "$tmp/check"; rmdir "$tmp"' EXIT

cat > "$tmp/check.c" <<'C'
#include <assert.h>
#include "rt-index-batch.h"

static RTIndexBuffer buffer(uint64_t h)
{
    if (h == 9) return (RTIndexBuffer){0x100000000ull, 6ull << 30}; // 6 GiB canonical span
    return (RTIndexBuffer){h << 24, 1u << 20};
}

int main(void)
{
    assert(rt_index_batch_requested(NULL));
    assert(rt_index_batch_requested("1"));
    assert(!rt_index_batch_requested("0"));
    assert(!rt_index_batch_requested(""));
    assert(!rt_index_batch_requested("10"));

    uint64_t w[65][10] = {0};
    RTIndexTile tiles[RT_INDEX_JOBS];
    RTIndexBuffer dst = buffer(3);
#define PLAN(words) rt_index_plan(&w[0][0], words, dst, tiles, buffer)

    // Plain 16-bit (pass 2) and plain 32-bit (pass 3).
    for (unsigned pass = 2; pass <= 3; ++pass) {
        for (unsigned i = 0; i < 65; ++i) {
            w[i][0] = 32u | (10u << 16);
            w[i][1] = pass;
            w[i][2] = 1 + i % 2;
            w[i][3] = pass == 2 ? 2 : 4;
            w[i][4] = 3;
            w[i][5] = 8192 * i;
            w[i][6] = 512;
            w[i][9] = 4;
        }
        RTIndexPlan p = PLAN(650);
        assert(p.jobs == 64 && p.groups == 64);
        assert(p.width == 256); // A narrow thread still covers two triangles.
        assert(tiles[1].address == buffer(2).base + w[1][3] && tiles[1].upper == UINT32_MAX && tiles[1].extra == 0);
        assert(PLAN(29).jobs == 2 && !PLAN(19).jobs);

        // Widen the group to finish the longest geometry in at most four rounds.
        for (unsigned i = 0; i < 64; ++i) w[i][6] = 1;
        w[0][6] = 513;
        p = PLAN(640);
        assert(p.jobs == 64 && p.width == (pass == 2 ? 96 : 160));
        w[0][6] = 1024;
        w[1][5] = 12288;
        assert(PLAN(640).width == (pass == 2 ? 128 : 256));
        // The rounded mean wins when the jobs have similar sizes.
        w[0][6] = w[1][6] = pass == 2 ? 65 : 33;
        assert(PLAN(20).width == 64);
        w[2][6] = 1025;
        assert(PLAN(30).jobs == 2);

        w[0][6] = 3;
        w[1][5] = pass == 2 ? 24 : 36;
        w[1][6] = 1;
        assert(PLAN(20).end == w[1][5] + 12);
        w[1][5] -= 4;
        assert(!PLAN(20).jobs);
        w[1][5] += 4;
#define REJECT(i, value) do { uint64_t x = w[1][i]; w[1][i] = (value); \
    assert(!PLAN(30).jobs); w[1][i] = x; } while (0)
        REJECT(0, w[0][0] | (1ull << 32));
        REJECT(0, 2u | (1u << 16));
        REJECT(1, 5 - pass);
        REJECT(1, 0);
        REJECT(2, 3);
        REJECT(2, 4);
        REJECT(3, 1);
        REJECT(3, UINT64_MAX);
        REJECT(3, 1u << 20);
        REJECT(3, (1u << 20) - 4);
        REJECT(4, 2);
        REJECT(5, UINT32_MAX - 3);
        REJECT(6, 0);
        REJECT(6, 1025);
        REJECT(7, 1);
        REJECT(8, 1ull << 32);

        // 64-bit source offset > 4 GiB inside a 6 GiB canonical span succeeds.
        w[0][2] = w[1][2] = 9;
        w[0][3] = 5ull << 30;
        w[1][3] = (5ull << 30) + 4096ull;
        w[0][6] = w[1][6] = 32;
        w[0][5] = 0; w[1][5] = 512;
        p = PLAN(20);
        assert(p.jobs == 2 && tiles[0].address == buffer(9).base + (5ull << 30));
        assert(tiles[1].address == buffer(9).base + (5ull << 30) + 4096ull);
        w[1][3] = (6ull << 30); // At end of buffer -> reject.
        assert(!PLAN(20).jobs);
    }

    // Packed console format 53 (pass 0).
    for (unsigned i = 0; i < 65; ++i) {
        w[i][0] = 32u | (10u << 16);
        w[i][1] = 0;
        w[i][2] = 9;
        w[i][3] = (5ull << 30) + 4096ull * i;
        w[i][4] = 3;
        w[i][5] = 16384 * i;
        w[i][6] = 2048;
        w[i][7] = i & 1; // swap allowed as 0 or 1
        w[i][8] = (i == 0) ? 0 : 128;
        w[i][9] = 4;
    }
    RTIndexPlan pp = PLAN(650);
    assert(pp.jobs == 64 && pp.groups == 64 && pp.width == 256);
    assert(tiles[0].address == buffer(9).base + (5ull << 30));
    assert(tiles[0].upper == UINT32_MAX);
    assert((tiles[0].extra >> 31) == 0u);
    assert((tiles[1].extra >> 31) == 1u);
    uint32_t expected_lim0 = (uint32_t)(((6ull << 30) - (5ull << 30)) >> 2);
    assert((tiles[0].extra & 0x3fffffffu) == expected_lim0);

    // Count cap 2048 accepted, 2049 rejected; swap=2 rejected; unaligned offset rejected.
    w[1][6] = 2049;
    assert(PLAN(30).jobs == 0);
    w[1][6] = 2048;
    w[1][7] = 2;
    assert(PLAN(30).jobs == 0);
    w[1][7] = 1;
    w[1][3] += 2;
    assert(PLAN(30).jobs == 0);
    w[1][3] -= 2;
    w[1][3] = 6ull << 30;
    assert(PLAN(30).jobs == 0);
}
C

cc -std=c11 -O2 -Wall -Wextra -Werror -I"$root/bridge/metal" "$tmp/check.c" -o "$tmp/check"
"$tmp/check"
echo "RT index planner checks passed"

run_metal=0
run_bench=0
if [ "$mode" = "--metal" ]; then
    run_metal=1
elif [ "$mode" = "--bench" ]; then
    run_metal=1
    run_bench=1
elif [ "$(uname -s)" = "Darwin" ] && [ -z "$mode" ]; then
    run_metal=1
fi
[ "$run_metal" -eq 1 ] || exit 0

cat > "$tmp/check.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>
#define HAYT_HAVE_RT_DIAG 1
enum { K_RT_DECODE = 32 };
static id<MTLDevice> device;
#define OBJ(h) ((__bridge id)(void *)(uintptr_t)(h))
static uint64_t mtl4_tlab_push(uint8_t *p, uint64_t g, size_t c, size_t *u, const void *s, size_t n, NSMutableArray *r, NSMutableArray **v)
{
    (void)p; (void)g; (void)c; (void)u; (void)s; (void)n; (void)r; (void)v;
    return 0;
}
#include "rt-index-batch.h"

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static uint64_t now_ns(void)
{
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

// Build a valid packed format-53 geometry buffer.
// Layout: 12-byte header, 16-byte block records, triangle dwords, 16-bit index stream.
static size_t build_packed_geom(uint8_t *dst, unsigned blocks, unsigned tris, unsigned oob_tri, unsigned trunc_words)
{
    (void)trunc_words;
    uint32_t *u = (uint32_t *)dst;
    u[0] = blocks;
    u[1] = tris;
    u[2] = 0;
    unsigned per_block = 32;
    for (unsigned b = 0; b < blocks; ++b) {
        uint32_t *rec = u + 3 + 4 * b;
        uint32_t base = b * per_block;
        rec[0] = ((base >> 16) & 1u) << 14;
        rec[1] = base & 0xFFFFu;
        rec[2] = 0;
        rec[3] = 0;
    }
    unsigned first = 12 + 16 * blocks;
    unsigned at = first + 4 * tris;
    for (unsigned t = 0; t < tris; ++t) {
        unsigned b = t % blocks;
        unsigned c0 = (t * 3) % per_block;
        unsigned c1 = (t * 3 + 1) % per_block;
        unsigned c2 = (t * 3 + 2) % per_block;
        u[(first >> 2) + t] = c0 | (c1 << 7) | (c2 << 14) | (b << 21);
    }
    uint16_t *idx = (uint16_t *)(dst + at);
    unsigned total_idx = blocks * per_block;
    for (unsigned i = 0; i < total_idx; ++i) idx[i] = (uint16_t)(1 + (i % 7));
    if (oob_tri < tris) {
        uint32_t tri = u[(first >> 2) + oob_tri];
        unsigned b = tri >> 21;
        unsigned c1 = (tri >> 7) & 0x7Fu;
        idx[b * per_block + c1] = 99;
    }
    return (at + 2 * total_idx + 3) & ~3u;
}

static NSString *scalar_rt_decode_src(void)
{
    return
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct Args { uint count, arg, bias, limit, most; };\n"
        @"static inline uint word(const device uint *src, constant Args &a, uint byte) {\n"
        @"    uint i = (a.bias + byte) >> 2; return i < a.limit ? src[i] : 0u;\n"
        @"}\n"
        @"static inline uint u16at(const device uint *src, constant Args &a, uint o) {\n"
        @"    uint abs_b = a.bias + o; uint i = abs_b >> 2;\n"
        @"    uint w = i < a.limit ? src[i] : 0u;\n"
        @"    return (w >> ((abs_b & 2u) * 8u)) & 0xFFFFu;\n"
        @"}\n"
        @"static uint3 corners(const device uint *src, constant Args &a, uint t, uint first, uint words, device atomic_uint *diag) {\n"
        @"    if (t >= a.count || t >= words) return uint3(0u);\n"
        @"    uint tri = word(src, a, first + 4u * t);\n"
        @"    uint rec = 12u + 16u * (tri >> 21);\n"
        @"    uint base = (((word(src, a, rec) >> 14) & 1u) << 16) | (word(src, a, rec + 4u) & 0xFFFFu);\n"
        @"    uint at = first + 4u * words;\n"
        @"    uint c0 = tri & 0x7Fu, c1 = (tri >> 7) & 0x7Fu, c2 = (tri >> 14) & 0x7Fu;\n"
        @"    if (a.arg != 0u) { uint c = c0; c0 = c2; c2 = c; }\n"
        @"    uint3 i = uint3(u16at(src, a, at + 2u * (base + c0)), u16at(src, a, at + 2u * (base + c1)), u16at(src, a, at + 2u * (base + c2)));\n"
        @"    if (a.most != 0u && any(i >= uint3(a.most))) {\n"
        @"        atomic_fetch_add_explicit(&diag[3], 1u, memory_order_relaxed); return uint3(0u);\n"
        @"    }\n"
        @"    return i;\n"
        @"}\n"
        @"kernel void rt_indices(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
        @"    constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]], uint p [[thread_position_in_grid]]) {\n"
        @"    if (2u * p >= a.count) return;\n"
        @"    uint blocks = word(src, a, 0u) & 0x1FFFFu;\n"
        @"    uint words = word(src, a, 4u);\n"
        @"    uint first = 12u + 16u * blocks;\n"
        @"    uint3 x = corners(src, a, 2u * p, first, words, diag);\n"
        @"    uint3 y = corners(src, a, 2u * p + 1u, first, words, diag);\n"
        @"    out[3u * p] = x.x | (x.y << 16);\n"
        @"    out[3u * p + 1u] = x.z | (y.x << 16);\n"
        @"    out[3u * p + 2u] = y.y | (y.z << 16);\n"
        @"}\n"
        @"static uint3 plain16_tri(const device uint *src, constant Args &a, uint t, device atomic_uint *diag) {\n"
        @"    if (t >= a.count) return uint3(0u);\n"
        @"    uint o = 6u * t;\n"
        @"    uint3 i = uint3(u16at(src, a, o), u16at(src, a, o + 2u), u16at(src, a, o + 4u));\n"
        @"    if (a.most != 0u && any(i >= uint3(a.most))) {\n"
        @"        atomic_fetch_add_explicit(&diag[0], 1u, memory_order_relaxed); return uint3(0u);\n"
        @"    }\n"
        @"    return i;\n"
        @"}\n"
        @"kernel void rt_plain_indices16(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
        @"    constant Args &a [[buffer(2)]], device atomic_uint *diag [[buffer(3)]], uint p [[thread_position_in_grid]]) {\n"
        @"    if (2u * p >= a.count) return;\n"
        @"    uint3 x = plain16_tri(src, a, 2u * p, diag);\n"
        @"    uint3 y = plain16_tri(src, a, 2u * p + 1u, diag);\n"
        @"    out[3u * p] = x.x | (x.y << 16);\n"
        @"    out[3u * p + 1u] = x.z | (y.x << 16);\n"
        @"    out[3u * p + 2u] = y.y | (y.z << 16);\n"
        @"}\n";
}

static void check_packed_parity(id<MTLDevice> gpu, id<MTLCommandQueue> queue, id<MTLComputePipelineState> scalar_ps)
{
    id<MTLComputePipelineState> batch_ps = rt_index_pipeline(gpu, 2);
    assert(batch_ps);

    // Three packed geometries in one batch:
    //  0: swap=0, odd count=513, most=8 (1 OOB tri at index 3 -> diag[3] += 1)
    //  1: swap=1, count=127, most=0 (no clamp, tests corner swap)
    //  2: swap=0, count=64, truncated limit (zeros past limit)
    id<MTLBuffer> src = [gpu newBufferWithLength:32768 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_s = [gpu newBufferWithLength:32768 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_b = [gpu newBufferWithLength:32768 options:MTLResourceStorageModeShared];
    id<MTLBuffer> diag_s = [gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> diag_b = [gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
    memset(src.contents, 0, src.length);
    memset(out_s.contents, 0xa5, out_s.length);
    memset(out_b.contents, 0xa5, out_b.length);
    memset(diag_s.contents, 0, 64);
    memset(diag_b.contents, 0, 64);

    uint8_t *sp = (uint8_t *)src.contents;
    size_t off0 = 0;
    size_t len0 = build_packed_geom(sp + off0, 4, 513, 3, 0);
    size_t off1 = (off0 + len0 + 15) & ~15u;
    size_t len1 = build_packed_geom(sp + off1, 2, 127, 5, 0);
    size_t off2 = (off1 + len1 + 15) & ~15u;
    (void)build_packed_geom(sp + off2, 2, 64, 999, 0);
    uint32_t lim2 = 16; // Truncated mid-table to force zero fallback reads.

    struct { uint32_t count, arg, bias, limit, most; } sargs[3] = {
        {513, 0, 0, (uint32_t)((src.length - off0) >> 2), 8},
        {127, 1, 0, (uint32_t)((src.length - off1) >> 2), 0},
        {64,  0, 0, lim2, 0},
    };
    uint32_t dst_off[3] = {0, 8192, 16384};
    uint64_t src_off[3] = {off0, off1, off2};
    RTIndexTile tiles[3] = {
        {src.gpuAddress + off0, dst_off[0], 513, 7u,         sargs[0].limit},
        {src.gpuAddress + off1, dst_off[1], 127, UINT32_MAX, sargs[1].limit | (1u << 31)},
        {src.gpuAddress + off2, dst_off[2], 64,  UINT32_MAX, sargs[2].limit},
    };

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:scalar_ps];
    [ce setBuffer:diag_s offset:0 atIndex:3];
    for (int i = 0; i < 3; ++i) {
        uint32_t threads = (sargs[i].count + 1) / 2;
        [ce setBuffer:src offset:src_off[i] atIndex:0];
        [ce setBuffer:out_s offset:dst_off[i] atIndex:1];
        [ce setBytes:&sargs[i] length:sizeof(sargs[i]) atIndex:2];
        [ce dispatchThreadgroups:MTLSizeMake((threads + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    assert(!cb.error);

    cb = [queue commandBuffer];
    ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:batch_ps];
    [ce useResource:src usage:MTLResourceUsageRead];
    [ce setBuffer:out_b offset:0 atIndex:1];
    [ce setBytes:tiles length:sizeof(tiles) atIndex:2];
    [ce setBuffer:diag_b offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    assert(!cb.error);

    assert(!memcmp(out_s.contents, out_b.contents, out_s.length));
    uint32_t *ds = diag_s.contents, *db = diag_b.contents;
    assert(ds[3] > 0 && ds[3] == db[3]);
    assert(!memcmp(ds, db, 64));
}

static void run_gpu_bench(id<MTLDevice> gpu, id<MTLCommandQueue> queue, id<MTLLibrary> slib)
{
    NSError *err = nil;
    // 1. Plain 16-bit (8x32 tris).
    {
        id<MTLComputePipelineState> scalar_ps = [gpu newComputePipelineStateWithFunction:[slib newFunctionWithName:@"rt_plain_indices16"] error:&err];
        id<MTLComputePipelineState> batch_ps = rt_index_pipeline(gpu, 0);
        assert(scalar_ps && batch_ps);
        const unsigned jobs = 8, tris = 32, repeats = 64;
        const size_t job_bytes = tris * 6;
        id<MTLBuffer> src = [gpu newBufferWithLength:jobs * job_bytes + 64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_s = [gpu newBufferWithLength:jobs * job_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_b = [gpu newBufferWithLength:jobs * job_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> diag = [gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
        uint16_t *sp = (uint16_t *)src.contents;
        for (unsigned i = 0; i < jobs * tris * 3; ++i) sp[i] = (uint16_t)(i % 64);

        struct { uint32_t count, arg, bias, limit, most; } sargs[8];
        RTIndexTile tiles[8];
        for (unsigned j = 0; j < jobs; ++j) {
            sargs[j].count = tris; sargs[j].arg = 0; sargs[j].bias = 0;
            sargs[j].limit = (uint32_t)(job_bytes / 4); sargs[j].most = 0;
            tiles[j] = (RTIndexTile){src.gpuAddress + j * job_bytes, (uint32_t)(j * job_bytes), tris, UINT32_MAX, 0};
        }
        double sg[20], sc[20], bg[20], bc[20];
        for (int r = 0; r < 20; ++r) {
            @autoreleasepool {
                uint64_t t0 = now_ns();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [ce setComputePipelineState:scalar_ps];
                [ce setBuffer:diag offset:0 atIndex:3];
                for (unsigned rep = 0; rep < repeats; ++rep) {
                    for (unsigned j = 0; j < jobs; ++j) {
                        [ce setBuffer:src offset:j * job_bytes atIndex:0];
                        [ce setBuffer:out_s offset:j * job_bytes atIndex:1];
                        [ce setBytes:&sargs[j] length:sizeof(sargs[j]) atIndex:2];
                        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }
                [ce endEncoding]; uint64_t t1 = now_ns(); [cb commit]; [cb waitUntilCompleted];
                sc[r] = (double)(t1 - t0) / 1e3 / repeats;
                sg[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;

                t0 = now_ns();
                cb = [queue commandBuffer];
                ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [ce setComputePipelineState:batch_ps];
                [ce useResource:src usage:MTLResourceUsageRead];
                [ce setBuffer:out_b offset:0 atIndex:1];
                [ce setBytes:tiles length:sizeof(tiles) atIndex:2];
                [ce setBuffer:diag offset:0 atIndex:3];
                for (unsigned rep = 0; rep < repeats; ++rep) {
                    [ce dispatchThreadgroups:MTLSizeMake(jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [ce endEncoding]; t1 = now_ns(); [cb commit]; [cb waitUntilCompleted];
                bc[r] = (double)(t1 - t0) / 1e3 / repeats;
                bg[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;
            }
        }
        qsort(sg, 20, sizeof(double), cmp_double); qsort(sc, 20, sizeof(double), cmp_double);
        qsort(bg, 20, sizeof(double), cmp_double); qsort(bc, 20, sizeof(double), cmp_double);
        double med_sg = 0.5 * (sg[9] + sg[10]), med_bg = 0.5 * (bg[9] + bg[10]);
        double med_sc = 0.5 * (sc[9] + sc[10]), med_bc = 0.5 * (bc[9] + bc[10]);
        printf("BENCH plain-16 (8x32 tris, 20x64 repeats on %s):\n", gpu.name.UTF8String ?: "GPU");
        printf("  GPU median: scalar=%.3f us  batched=%.3f us  delta=%+.1f%%\n", med_sg, med_bg, (med_bg - med_sg) / med_sg * 100.0);
        printf("  CPU encode: scalar=%.3f us  batched=%.3f us  delta=%+.1f%%\n", med_sc, med_bc, (med_bc - med_sc) / med_sc * 100.0);
    }

    // 2. Packed format 53 (16x256 tris).
    {
        id<MTLComputePipelineState> scalar_ps = [gpu newComputePipelineStateWithFunction:[slib newFunctionWithName:@"rt_indices"] error:&err];
        id<MTLComputePipelineState> batch_ps = rt_index_pipeline(gpu, 2);
        assert(scalar_ps && batch_ps);
        const unsigned jobs = 16, tris = 256, repeats = 64;
        const size_t dst_stride = tris * 6;
        id<MTLBuffer> src = [gpu newBufferWithLength:jobs * 4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_s = [gpu newBufferWithLength:jobs * dst_stride options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_b = [gpu newBufferWithLength:jobs * dst_stride options:MTLResourceStorageModeShared];
        id<MTLBuffer> diag = [gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset(src.contents, 0, src.length);

        struct { uint32_t count, arg, bias, limit, most; } sargs[16];
        RTIndexTile tiles[16];
        size_t off = 0;
        uint64_t src_off[16];
        for (unsigned j = 0; j < jobs; ++j) {
            src_off[j] = off;
            size_t len = build_packed_geom((uint8_t *)src.contents + off, 4, tris, 9999, 0);
            uint32_t lim = (uint32_t)((src.length - off) >> 2);
            sargs[j].count = tris; sargs[j].arg = j & 1; sargs[j].bias = 0;
            sargs[j].limit = lim; sargs[j].most = 64;
            tiles[j] = (RTIndexTile){src.gpuAddress + off, j * (uint32_t)dst_stride, tris, 63u, lim | ((j & 1) ? (1u << 31) : 0u)};
            off = (off + len + 15) & ~15u;
        }
        double sg[20], sc[20], bg[20], bc[20];
        for (int r = 0; r < 20; ++r) {
            @autoreleasepool {
                uint64_t t0 = now_ns();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [ce setComputePipelineState:scalar_ps];
                [ce setBuffer:diag offset:0 atIndex:3];
                for (unsigned rep = 0; rep < repeats; ++rep) {
                    for (unsigned j = 0; j < jobs; ++j) {
                        [ce setBuffer:src offset:src_off[j] atIndex:0];
                        [ce setBuffer:out_s offset:j * dst_stride atIndex:1];
                        [ce setBytes:&sargs[j] length:sizeof(sargs[j]) atIndex:2];
                        [ce dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }
                [ce endEncoding]; uint64_t t1 = now_ns(); [cb commit]; [cb waitUntilCompleted];
                sc[r] = (double)(t1 - t0) / 1e3 / repeats;
                sg[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;

                t0 = now_ns();
                cb = [queue commandBuffer];
                ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [ce setComputePipelineState:batch_ps];
                [ce useResource:src usage:MTLResourceUsageRead];
                [ce setBuffer:out_b offset:0 atIndex:1];
                [ce setBytes:tiles length:sizeof(tiles) atIndex:2];
                [ce setBuffer:diag offset:0 atIndex:3];
                for (unsigned rep = 0; rep < repeats; ++rep) {
                    [ce dispatchThreadgroups:MTLSizeMake(jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [ce endEncoding]; t1 = now_ns(); [cb commit]; [cb waitUntilCompleted];
                bc[r] = (double)(t1 - t0) / 1e3 / repeats;
                bg[r] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;
            }
        }
        qsort(sg, 20, sizeof(double), cmp_double); qsort(sc, 20, sizeof(double), cmp_double);
        qsort(bg, 20, sizeof(double), cmp_double); qsort(bc, 20, sizeof(double), cmp_double);
        double med_sg = 0.5 * (sg[9] + sg[10]), med_bg = 0.5 * (bg[9] + bg[10]);
        double med_sc = 0.5 * (sc[9] + sc[10]), med_bc = 0.5 * (bc[9] + bc[10]);
        printf("BENCH packed-53 (16x256 tris, 20x64 repeats on %s):\n", gpu.name.UTF8String ?: "GPU");
        printf("  GPU median: scalar=%.3f us  batched=%.3f us  delta=%+.1f%%\n", med_sg, med_bg, (med_bg - med_sg) / med_sg * 100.0);
        printf("  CPU encode: scalar=%.3f us  batched=%.3f us  delta=%+.1f%%\n", med_sc, med_bc, (med_bc - med_sc) / med_sc * 100.0);
    }
}

int main(int argc, const char **argv)
{
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [gpu newCommandQueue];
        assert(queue);
        NSError *err = nil;
        id<MTLLibrary> slib = [gpu newLibraryWithSource:scalar_rt_decode_src() options:nil error:&err];
        assert(slib);
        id<MTLComputePipelineState> scalar_packed = [gpu newComputePipelineStateWithFunction:[slib newFunctionWithName:@"rt_indices"] error:&err];
        assert(scalar_packed);

        for (unsigned wide = 0; wide < 2; ++wide) {
            id<MTLComputePipelineState> ps = rt_index_pipeline(gpu, wide);
            assert(ps);
            unsigned stride = wide ? 4 : 2, bias = wide ? 4 : 2;
            uint8_t expected[16384];
            memset(expected, 0xa5, sizeof expected);
            id<MTLBuffer> src = [gpu newBufferWithLength:16384 options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [gpu newBufferWithLength:sizeof expected options:MTLResourceStorageModeShared];
            id<MTLBuffer> diag = [gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
            memcpy(out.contents, expected, sizeof expected);
            memset(diag.contents, 0, 64);
            RTIndexTile t[] = {{src.gpuAddress + bias, 0, 513, 8, 0},
                               {src.gpuAddress + bias, 7168, 1, UINT32_MAX, 0}};
            for (unsigned i = 0; i < 513 * 3; ++i) {
                uint32_t v = i == 1 ? 9 : 1 + i % 8, at = i * stride;
                memcpy((uint8_t *)src.contents + bias + at, &v, stride);
                if (i < 3) memcpy(expected + 7168 + at, &v, stride);
                if (i < 3) v = 0;
                memcpy(expected + at, &v, stride);
            }
            if (!wide) {
                memset(expected + 513 * 6, 0, 6);
                memset(expected + 7168 + 6, 0, 6);
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ps];
            [ce useResource:src usage:MTLResourceUsageRead];
            [ce setBuffer:out offset:0 atIndex:1];
            [ce setBytes:t length:sizeof(t) atIndex:2];
            [ce setBuffer:diag offset:0 atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(!cb.error && !memcmp(out.contents, expected, sizeof expected));
            uint32_t *counts = diag.contents;
            assert(counts[wide] == 1 && !counts[1 - wide]);
        }

        check_packed_parity(gpu, queue, scalar_packed);

        // Placement heap filter: "direct textures" slabs are allowed as read-only src only.
        device = gpu;
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModeShared;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = 65536;
        id<MTLHeap> dt_heap = [gpu newHeapWithDescriptor:hd];
        dt_heap.label = @"direct textures";
        id<MTLBuffer> dt_buf = [dt_heap newBufferWithLength:65536
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked offset:0];
        assert(dt_buf != nil);
        uint64_t dt_h = (uint64_t)(uintptr_t)(__bridge void *)dt_buf;
        RTIndexBuffer src_ok = rt_index_src_buffer(dt_h);
        RTIndexBuffer dst_no = rt_index_dst_buffer(dt_h);
        assert(src_ok.base == dt_buf.gpuAddress && src_ok.bytes == dt_buf.length);
        assert(dst_no.base == 0 && dst_no.bytes == 0);

        id<MTLHeap> other_heap = [gpu newHeapWithDescriptor:hd];
        other_heap.label = @"alias pool";
        id<MTLBuffer> other_buf = [other_heap newBufferWithLength:65536
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked offset:0];
        assert(other_buf != nil);
        uint64_t other_h = (uint64_t)(uintptr_t)(__bridge void *)other_buf;
        assert(rt_index_src_buffer(other_h).base == 0);
        assert(rt_index_dst_buffer(other_h).base == 0);

        if (argc == 2 && !strcmp(argv[1], "--bench")) {
            run_gpu_bench(gpu, queue, slib);
        }
    }
}
OBJC

clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unused-function -I"$root/bridge/metal" "$tmp/check.m" \
    -framework Foundation -framework Metal -o "$tmp/check"
if [ "$run_bench" -eq 1 ]; then
    "$tmp/check" --bench
else
    "$tmp/check"
fi
echo "RT index Metal checks passed (plain-16, plain-32, packed-53)"
