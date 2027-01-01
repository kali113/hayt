#!/bin/sh
# The sampler's LOD bias on explicit-level samples, through translated (Direct-AIR) code on the Mac's GPU.
# D3D adds the sampler's MipLODBias to SampleLevel's level and to SampleCmpLevelZero's level 0 (D3D11.3
# functional spec, 22.4.18 and 22.4.20). Both ways of applying it must give that: the bias in the Metal
# sampler (Apple 9 and 10, macOS 26+), and the bias in the sampler's entry, added by the shader.
set -eu
cd "$(dirname "$0")/../.."
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-sample-lod.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
HAYT_AIR_DUMP_DIR="$TMP" cargo test -p hayt-shader --locked --lib emit::air::lower::tests::air_sample_lod_dump_fixture -- --ignored --exact >/dev/null
cat > "$TMP/run.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static id<MTLTexture> mips(id<MTLDevice> d, id<MTLCommandQueue> q, MTLPixelFormat format, float step) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:16 height:16 mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [d newTextureWithDescriptor:td];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (NSUInteger l = 0; l < 5; l++) {
        NSUInteger n = 16 >> l;
        float texels[256];
        for (NSUInteger i = 0; i < n * n; i++) texels[i] = l * step;
        id<MTLBuffer> b = [d newBufferWithBytes:texels length:n * n * 4 options:MTLResourceStorageModeShared];
        [blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:n * 4 sourceBytesPerImage:n * n * 4
                  sourceSize:MTLSizeMake(n, n, 1) toTexture:t destinationSlice:0 destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return t;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSData *hair = [NSData dataWithContentsOfFile:@(argv[1])];
        uint32_t h[4];
        memcpy(h, hair.bytes, sizeof h);
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (![d supportsFamily:MTLGPUFamilyApple7]) { puts("sample-lod: SKIPPED, NOT CHECKED: no Apple GPU here"); return 0; }
        NSError *e = nil;
        dispatch_data_t data = dispatch_data_create((const uint8_t *)hair.bytes + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [d newLibraryWithData:data error:&e];
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main"] error:&e];
        if (!p) { fprintf(stderr, "pipeline: %s\n", e.description.UTF8String); return 1; }
        id<MTLCommandQueue> q = [d newCommandQueue];
        id<MTLTexture> colour = mips(d, q, MTLPixelFormatR32Float, 1.0f), depth = mips(d, q, MTLPixelFormatDepth32Float, 0.1f);
        int wrong = 0;
        // The bias in the Metal sampler (native), or in the sampler's entry.
        const struct { int native; float bias, min_lod, level, compare; } c[] = {
            { 1, -0.75f, 0, 1.25f, 0 }, { 0, -0.75f, 0, 1.25f, 0 }, { 1, 3.0f, 0, 4.0f, 1 }, { 0, 3.0f, 0, 4.0f, 1 },
        };
        for (int k = 0; k < 4; k++) {
            if (c[k].native && ![d supportsFamily:MTLGPUFamilyApple9]) continue;
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.mipFilter = MTLSamplerMipFilterLinear;
            sd.compareFunction = MTLCompareFunctionLess;
            sd.supportArgumentBuffers = YES;
            if (c[k].native) {
                if (@available(macOS 26.0, *)) sd.lodBias = c[k].bias; else continue;
            }
            id<MTLSamplerState> s = [d newSamplerStateWithDescriptor:sd];
            id<MTLBuffer> heap = [d newBufferWithLength:(32 << 20) + 4096 options:MTLResourceStorageModeShared];
            id<MTLBuffer> table = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [d newBufferWithLength:8 options:MTLResourceStorageModeShared];
            id<MTLBuffer> top = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
            uint64_t *textures = (uint64_t *)((uint8_t *)heap.contents + (32 << 20));
            id<MTLTexture> t[2] = { colour, depth };
            for (int i = 0; i < 2; i++) {
                MTLResourceID rid = t[i].gpuResourceID;
                memcpy(&textures[2 * i], &rid, 8);
                memcpy(&textures[2 * i + 1], &c[k].min_lod, 4);
            }
            MTLResourceID sid = s.gpuResourceID;
            memcpy(table.contents, &sid, 8);
            float entry[2] = { c[k].native ? 0 : c[k].bias, c[k].native ? 0 : c[k].bias };
            memcpy((uint8_t *)table.contents + 8, entry, 8);
            ((uint64_t *)top.contents)[0] = out.gpuAddress;
            ((uint64_t *)top.contents)[1] = table.gpuAddress;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:p];
            [ce setBuffer:heap offset:0 atIndex:0];
            [ce setBuffer:heap offset:0 atIndex:1];
            [ce setBuffer:top offset:0 atIndex:2];
            [ce useResource:colour usage:MTLResourceUsageRead];
            [ce useResource:depth usage:MTLResourceUsageRead];
            [ce useResource:table usage:MTLResourceUsageRead];
            [ce useResource:out usage:MTLResourceUsageWrite];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "dispatch failed\n"); return 1; }
            const float *got = out.contents;
            // Level 0 biased by -0.75 stays level 0 (compare 0.25 < 0.0), by 3 reads level 3 (0.25 < 0.3).
            float level = c[k].bias > 0 ? 4.0f : c[k].level;
            printf("sample-lod (%s bias %+.2f): level %.2f (expected %.2f), level-zero compare %.0f (expected %.0f)\n",
                   c[k].native ? "sampler" : "shader", c[k].bias, got[0], level, got[1], c[k].compare);
            if (got[0] != level || got[1] != c[k].compare) wrong = 1;
        }
        if (wrong) return 1;
        puts("sample-lod: PASS");
        return 0;
    }
}
OBJC
/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal "$TMP/run.m" -o "$TMP/run"
"$TMP/run" "$TMP/lod.hair"
