#!/bin/sh
# Synthetic Metal 3 + Metal 4 GPU test for opt-in GPU-only K_DRAIN synchronization
# (`HAYT_DRAIN_GPU=shared`): verifies env parsing, bridge wiring, and untracked
# producer->consumer indirect dispatch visibility across split command buffers using
# MTLSharedEvent (without carrying an intra-CB MTLFence across the event boundary on
# Metal 3, and via signalEvent/waitForEvent between commits on MTL4CommandQueue).
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PREAMBLE="$ROOT/bridge/metal/bridge-preamble.h"
SUBMIT="$ROOT/bridge/metal/bridge-submit.h"
MTL4="$ROOT/bridge/metal/mtl4-cmd-submit.h"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-drain-gpu-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

grep -Fq 'static int drain_gpu_shared_env(const char *v)' "$PREAMBLE"
grep -Fq '[_pre_cb encodeSignalEvent:drain_shared_ev value:dseq];' "$SUBMIT"
grep -Fq '[commands encodeWaitForEvent:drain_shared_ev value:dseq];' "$SUBMIT"
grep -Fq 'if (!skip_fence_wait) [compute waitForFence:fence];' "$SUBMIT"
grep -Fq 'if (!skip_fence_wait) [blit waitForFence:fence];' "$SUBMIT"
grep -Fq 'if (!skip_fence_wait) [accel waitForFence:fence];' "$SUBMIT"
grep -Fq 'if (!skip_fence_wait) [render waitForFence:fence beforeStages:ALL_RENDER];' "$SUBMIT"
grep -Fq 'hg_tell(q4, drain_shared_ev, _dv);' "$MTL4"
grep -Fq 'hg_wait_own(q4, drain_shared_ev, _dv);' "$MTL4"

{
    cat <<'HEAD'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
HEAD
    sed -n '/^static int drain_gpu_shared_env(const char \*v)/,/^}/p' "$PREAMBLE"
    cat <<'BODY'

static const char *SHADER_SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct IndArgs { uint gx; uint gy; uint gz; uint marker; };\n"
    "kernel void fill_args(device IndArgs *args [[buffer(0)]],\n"
    "                      constant uint &iter [[buffer(1)]],\n"
    "                      uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid == 0) {\n"
    "        args->gx = 4;\n"
    "        args->gy = 1;\n"
    "        args->gz = 1;\n"
    "        args->marker = 0x5A000000u | iter;\n"
    "    }\n"
    "}\n"
    "kernel void consume_indirect(device const IndArgs *args [[buffer(0)]],\n"
    "                             device uint *out [[buffer(1)]],\n"
    "                             uint gid [[threadgroup_position_in_grid]]) {\n"
    "    out[gid] = args->marker + gid;\n"
    "}\n";

int main(void)
{
    @autoreleasepool {
        assert(!drain_gpu_shared_env(NULL));
        assert(!drain_gpu_shared_env(""));
        assert(!drain_gpu_shared_env("0"));
        assert(!drain_gpu_shared_env("off"));
        assert(drain_gpu_shared_env("shared"));
        assert(drain_gpu_shared_env("1"));

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("drain-gpu-shared: no Apple Silicon Metal device (paravirtual/headless); skipping GPU check");
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SHADER_SRC]
                                               options:nil error:&err];
        assert(lib != nil);
        id<MTLComputePipelineState> p_fill =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fill_args"] error:&err];
        id<MTLComputePipelineState> p_cons =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"consume_indirect"] error:&err];
        assert(p_fill && p_cons);

        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> ind_buf = [dev newBufferWithLength:64 options:opts];
        id<MTLBuffer> out_buf = [dev newBufferWithLength:64 options:opts];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t seq = 0;

        // Metal 3 split CBs ordered solely by MTLSharedEvent.
        id<MTLCommandQueue> q3 = [dev newCommandQueue];
        for (uint32_t iter = 0; iter < 32; iter++) {
            memset(ind_buf.contents, 0, 64);
            memset(out_buf.contents, 0, 64);

            id<MTLCommandBuffer> cb1 = [q3 commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> c1 = [cb1 computeCommandEncoder];
            [c1 setComputePipelineState:p_fill];
            [c1 setBuffer:ind_buf offset:0 atIndex:0];
            [c1 setBytes:&iter length:sizeof(iter) atIndex:1];
            [c1 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [c1 endEncoding];
            uint64_t v = ++seq;
            [cb1 encodeSignalEvent:ev value:v];
            [cb1 commit];

            id<MTLCommandBuffer> cb2 = [q3 commandBufferWithUnretainedReferences];
            [cb2 encodeWaitForEvent:ev value:v];
            id<MTLComputeCommandEncoder> c2 = [cb2 computeCommandEncoder];
            [c2 setComputePipelineState:p_cons];
            [c2 setBuffer:ind_buf offset:0 atIndex:0];
            [c2 setBuffer:out_buf offset:0 atIndex:1];
            [c2 dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:0
                                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [c2 endEncoding];
            uint64_t done_v = ++seq;
            [cb2 encodeSignalEvent:ev value:done_v];
            [cb2 commit];
            assert([ev waitUntilSignaledValue:done_v timeoutMS:5000]);

            const uint32_t *out = (const uint32_t *)out_buf.contents;
            for (uint32_t g = 0; g < 4; g++) {
                assert(out[g] == ((0x5A000000u | iter) + g));
            }
        }

        // Metal 4 split CBs ordered solely by q4 signalEvent/waitForEvent.
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTL4CommandAllocator> a1 = [dev newCommandAllocator];
            id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
            id<MTL4CommandBuffer> cb1 = [dev newCommandBuffer];
            id<MTL4CommandBuffer> cb2 = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 4;
            id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
            assert(q4 && a1 && a2 && cb1 && cb2 && at);
            id<MTLBuffer> iter_buf = [dev newBufferWithLength:16 options:opts];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 8;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rd error:&err];
            assert(rs);
            [rs addAllocation:ind_buf];
            [rs addAllocation:out_buf];
            [rs addAllocation:iter_buf];
            [rs commit];
            [q4 addResidencySet:rs];

            for (uint32_t iter = 0; iter < 32; iter++) {
                memset(ind_buf.contents, 0, 64);
                memset(out_buf.contents, 0, 64);
                *(uint32_t *)iter_buf.contents = iter;
                [a1 reset];
                [a2 reset];

                [cb1 beginCommandBufferWithAllocator:a1];
                id<MTL4ComputeCommandEncoder> c1 = [cb1 computeCommandEncoder];
                [c1 setComputePipelineState:p_fill];
                [at setAddress:ind_buf.gpuAddress atIndex:0];
                [at setAddress:iter_buf.gpuAddress atIndex:1];
                [c1 setArgumentTable:at];
                [c1 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [c1 endEncoding];
                [cb1 endCommandBuffer];

                [cb2 beginCommandBufferWithAllocator:a2];
                id<MTL4ComputeCommandEncoder> c2 = [cb2 computeCommandEncoder];
                [c2 setComputePipelineState:p_cons];
                [at setAddress:ind_buf.gpuAddress atIndex:0];
                [at setAddress:out_buf.gpuAddress atIndex:1];
                [c2 setArgumentTable:at];
                [c2 dispatchThreadgroupsWithIndirectBuffer:ind_buf.gpuAddress
                                     threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [c2 endEncoding];
                [cb2 endCommandBuffer];

                uint64_t v = ++seq;
                uint64_t done_v = ++seq;
                [q4 commit:&cb1 count:1];
                [q4 signalEvent:ev value:v];
                [q4 waitForEvent:ev value:v];
                [q4 commit:&cb2 count:1];
                [q4 signalEvent:ev value:done_v];
                assert([ev waitUntilSignaledValue:done_v timeoutMS:5000]);

                const uint32_t *out = (const uint32_t *)out_buf.contents;
                for (uint32_t g = 0; g < 4; g++) {
                    assert(out[g] == ((0x5A000000u | iter) + g));
                }
            }
        }
    }
    return 0;
}
BODY
} > "$TMP/check.m"

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -fobjc-arc -Wall -Wextra -Werror \
    -framework Foundation -framework Metal "$TMP/check.m" -o "$TMP/check"
"$TMP/check"
echo "drain-gpu-shared: ok"
