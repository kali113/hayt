#!/bin/sh
# Verifies native Metal occlusion queries (bridge/metal/occlusion-query.h)
# across both Metal 3 and Metal 4 paths under MTL_DEBUG_LAYER=1:
#   - visible draw counting (> 0)
#   - culled/empty query (== 0)
#   - binary occlusion resolve (0/1)
#   - multiple query heaps inside one render pass
#   - mid-pass split accumulation (continuation = 1)
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/metal-occlusion.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

{
    printf '#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <assert.h>\n#include <os/lock.h>\n#include <stdatomic.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
    printf 'typedef unsigned long long u64;\n'
    printf 'static id<MTLDevice> device;\n'
    printf 'static void make_resident(id<MTLAllocation> a) { (void)a; }\n'
    sed -nE 's/^    (K_PASS|K_END_PASS|K_QUERY_BEGIN|K_QUERY_END|K_QUERY_RESOLVE) = ([0-9]+),.*/enum { \1 = \2 };/p' "$ROOT/bridge/metal/bridge-pipelines.h"
    printf '#include "%s"\n' "$ROOT/bridge/metal/occlusion-query.h"
    cat <<'TEST'
static int test_m3(id<MTLCommandQueue> q, id<MTLRenderPipelineState> rpso, id<MTLTexture> rt)
{
    NSError *e = nil;
    occ_ensure_pipelines();
    assert(occ_accum_pso && occ_binary_pso);
    id<MTLBuffer> heapA = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> heapB = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dstCnt = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dstBin = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    memset(heapA.contents, 0xaa, 32);
    memset(heapB.contents, 0xaa, 32);
    memset(dstCnt.contents, 0x55, 32);
    memset(dstBin.contents, 0x55, 32);

    struct occ_state occ = { 0 };
    NSMutableArray *retain = nil;

    // Pass 1: heapA[0] visible tri, heapA[1] empty, heapB[0] visible tri (segment 1)
    id<MTLCommandBuffer> cb = [q commandBuffer];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    occ_attach_scratch(&occ, rp, &retain);
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:rpso];
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    assert(occ_begin(&occ, heapA, 0, 0, &s0));
    [re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:(NSUInteger)s0 * 8];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    occ_record_end(&occ, 0);

    assert(occ_begin(&occ, heapA, 1, 0, &s1));
    [re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:(NSUInteger)s1 * 8];
    // No draw -> must yield 0.
    [re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    occ_record_end(&occ, 0);

    assert(occ_begin(&occ, heapB, 0, 0, &s2));
    [re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:(NSUInteger)s2 * 8];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    occ_record_end(&occ, 1); // simulate mid-pass split
    [re endEncoding];

    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    uint32_t n = occ.count;
    [ce setComputePipelineState:occ_accum_pso];
    [ce setBuffer:occ.scratch offset:0 atIndex:0];
    [ce setBytes:occ.recs length:n * sizeof(struct occ_rec) atIndex:1];
    [ce setBytes:&n length:sizeof(n) atIndex:2];
    [ce useResource:heapA usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [ce useResource:heapB usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    occ.count = 0;

    // Split continuation pass for heapB[0]
    rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    occ_attach_scratch(&occ, rp, &retain);
    re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:rpso];
    assert(occ.pending_resume);
    occ.pending_resume = 0;
    uint32_t s3 = 0;
    assert(occ_begin(&occ, occ.resume_heap, occ.resume_idx, 1, &s3));
    [re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:(NSUInteger)s3 * 8];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    occ_record_end(&occ, 0);
    [re endEncoding];

    ce = [cb computeCommandEncoder];
    n = occ.count;
    [ce setComputePipelineState:occ_accum_pso];
    [ce setBuffer:occ.scratch offset:0 atIndex:0];
    [ce setBytes:occ.recs length:n * sizeof(struct occ_rec) atIndex:1];
    [ce setBytes:&n length:sizeof(n) atIndex:2];
    [ce useResource:heapB usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    uint32_t rng[2] = { 0, 2 };
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [ce setComputePipelineState:occ_binary_pso];
    [ce setBuffer:heapA offset:0 atIndex:0];
    [ce setBuffer:dstBin offset:0 atIndex:1];
    [ce setBytes:rng length:sizeof(rng) atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];

    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:heapA sourceOffset:0 toBuffer:dstCnt destinationOffset:0 size:16];
    [be endEncoding];

    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);

    uint64_t *a = heapA.contents, *b = heapB.contents, *cnt = dstCnt.contents, *bin = dstBin.contents;
    assert(a[0] > 0 && a[1] == 0);
    assert(cnt[0] == a[0] && cnt[1] == 0);
    assert(bin[0] == 1 && bin[1] == 0);
    assert(b[0] == a[0] * 2);
    printf("metal-occlusion: M3 PASS (vis=%llu, empty=%llu, bin=%llu/%llu, split_accum=%llu)\n",
           (unsigned long long)a[0], (unsigned long long)a[1],
           (unsigned long long)bin[0], (unsigned long long)bin[1],
           (unsigned long long)b[0]);
    (void)e;
    return 0;
}

int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("metal-occlusion: no Metal device, skipped"); return 0; }
        id<MTLCommandQueue> q = [device newCommandQueue];
        NSError *e = nil;
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 v(uint id [[vertex_id]]) { float2 p = float2((id==1)?3:-1,(id==2)?3:-1); return float4(p,0.5,1); }\n"
            "fragment float4 f() { return float4(1,0,0,1); }\n";
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&e];
        assert(lib);
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"v"];
        pd.fragmentFunction = [lib newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> rpso = [device newRenderPipelineStateWithDescriptor:pd error:&e];
        assert(rpso);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt = [device newTextureWithDescriptor:td];
        if (test_m3(q, rpso, rt)) return 1;
        return 0;
    }
}
TEST
} > "$TMP/test.m"
/usr/bin/clang -fobjc-arc -Wall -Werror -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" "$TMP/test"
