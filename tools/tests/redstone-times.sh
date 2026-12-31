#!/bin/sh
# Compiles and executes the Metal kernels in bridge/metal/redstone-times.h
# (rb_shares, rb_between, rb_first) for both SDR and HDR (RS_PQ=1) on the local GPU.
# Requires no AMD Redstone files and no title assets.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/test_times.mm" <<'MM'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "redstone-times.h"

static id<MTLTexture> make_tex(id<MTLDevice> dev, MTLPixelFormat fmt, NSUInteger w, NSUInteger h, MTLTextureUsage usage)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = usage;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    assert(t);
    return t;
}

static void check_variant(id<MTLDevice> dev, id<MTLCommandQueue> q, BOOL hdr)
{
    const NSUInteger W = 96, H = 96, MW = W / 3, MH = H / 3;
    MTLPixelFormat fmt = hdr ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeRelaxed;
    NSMutableDictionary *macros = [@{ @"RS_W": @(W), @"RS_H": @(H) } mutableCopy];
    if (hdr) macros[@"RS_PQ"] = @1;
    opts.preprocessorMacros = macros;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(rsnet::TIMES) options:opts error:&err];
    assert(lib && !err);

    id<MTLComputePipelineState> p_shares = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rb_shares"] error:&err];
    id<MTLComputePipelineState> p_shares_neural = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rb_shares_neural"] error:&err];
    id<MTLComputePipelineState> p_between = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rb_between"] error:&err];
    id<MTLComputePipelineState> p_first = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rb_first"] error:&err];
    assert(p_shares && p_shares_neural && p_between && p_first && !err);

    id<MTLTexture> before = make_tex(dev, fmt, W, H, MTLTextureUsageShaderRead);
    id<MTLTexture> now = make_tex(dev, fmt, W, H, MTLTextureUsageShaderRead);
    id<MTLTexture> middle = make_tex(dev, fmt, W, H, MTLTextureUsageShaderRead);
    id<MTLTexture> out_b = make_tex(dev, fmt, W, H, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);
    id<MTLTexture> out_f = make_tex(dev, fmt, W, H, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);
    id<MTLTexture> way_b = make_tex(dev, MTLPixelFormatRG16Float, W, H, MTLTextureUsageShaderRead);
    id<MTLTexture> way_n = make_tex(dev, MTLPixelFormatRG16Float, W, H, MTLTextureUsageShaderRead);
    id<MTLTexture> half_b = make_tex(dev, MTLPixelFormatRG32Uint, MW, MH, MTLTextureUsageShaderRead);
    id<MTLTexture> half_n = make_tex(dev, MTLPixelFormatRG32Uint, MW, MH, MTLTextureUsageShaderRead);
    id<MTLTexture> moved_b = make_tex(dev, MTLPixelFormatRG32Uint, MW, MH, MTLTextureUsageShaderRead);
    id<MTLTexture> moved_n = make_tex(dev, MTLPixelFormatRG32Uint, MW, MH, MTLTextureUsageShaderRead);
    id<MTLTexture> shares = make_tex(dev, MTLPixelFormatRGBA16Float, (W + 15) / 16 * 4, (H + 15) / 16 * 4,
                                     MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLTexture> shares_neural = make_tex(dev, MTLPixelFormatRGBA16Float, shares.width, shares.height,
                                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    id<MTLTexture> neural_planar = make_tex(dev, MTLPixelFormatR16Float, shares.width, shares.height * 5,
                                            MTLTextureUsageShaderRead);

    // Verify bit-exact parity between rb_shares (packed scratch) and rb_shares_neural (planar R16F IOSurface).
    {
        const NSUInteger SW = shares.width, SH = shares.height;
        std::vector<uint16_t> pbuf((SH + 1) * 962 * 6, 0);
        std::vector<uint16_t> ptex(SW * SH * 5, 0);
        for (NSUInteger y = 0; y < SH; y++) {
            for (NSUInteger x = 0; x < SW; x++) {
                const __fp16 vals[5] = {
                    __fp16(0.05f + 0.01f * float((x + y) % 7)),
                    __fp16(0.10f + 0.02f * float((x * 3 + y) % 5)),
                    __fp16(0.30f + 0.03f * float((x + y * 2) % 9)),
                    __fp16(0.20f + 0.01f * float((x * 5 + y * 3) % 11)),
                    __fp16(0.15f + 0.02f * float((x + y) % 4)),
                };
                for (int c = 0; c < 5; c++) {
                    uint16_t bits = 0;
                    memcpy(&bits, &vals[c], sizeof bits);
                    pbuf[((y + 1) * 962 + (x + 1)) * 6 + size_t(c)] = bits;
                    ptex[(size_t(c) * SH + y) * SW + x] = bits;
                }
            }
        }
        id<MTLBuffer> pb = [dev newBufferWithBytes:pbuf.data() length:pbuf.size() * 2 options:MTLResourceStorageModeShared];
        assert(pb);
        [neural_planar replaceRegion:MTLRegionMake2D(0, 0, SW, SH * 5) mipmapLevel:0 withBytes:ptex.data() bytesPerRow:SW * 2];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_shares];
        [e setBuffer:pb offset:0 atIndex:0];
        [e setTexture:shares atIndex:0];
        [e dispatchThreads:MTLSizeMake(SW, SH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e setComputePipelineState:p_shares_neural];
        [e setTexture:neural_planar atIndex:0];
        [e setTexture:shares_neural atIndex:1];
        [e dispatchThreads:MTLSizeMake(SW, SH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        std::vector<uint16_t> out_a(SW * SH * 4), out_b_s(SW * SH * 4);
        [shares getBytes:out_a.data() bytesPerRow:SW * 8 fromRegion:MTLRegionMake2D(0, 0, SW, SH) mipmapLevel:0];
        [shares_neural getBytes:out_b_s.data() bytesPerRow:SW * 8 fromRegion:MTLRegionMake2D(0, 0, SW, SH) mipmapLevel:0];
        assert(out_a == out_b_s);
    }

    const NSUInteger rows = (H + 15) / 16 * 4 + 1;
    std::vector<uint16_t> sbuf_data(rows * 962 * 6, 0);
    for (NSUInteger y = 0; y < rows; y++) {
        for (NSUInteger x = 0; x < 962; x++) {
            // Put weight on network-flow blend (channels 2+3).
            sbuf_data[(y * 962 + x) * 6 + 2] = 0x3c00; // 1.0h
        }
    }
    id<MTLBuffer> sbuf = [dev newBufferWithBytes:sbuf_data.data() length:sbuf_data.size() * 2 options:MTLResourceStorageModeShared];
    assert(sbuf);

    // Fill synthetic images with a constant grey/color bar so output values are deterministic & finite.
    if (hdr) {
        std::vector<uint16_t> px(W * H * 4, 0x3800); // 0.5h
        MTLRegion r = MTLRegionMake2D(0, 0, W, H);
        [before replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 8];
        [now replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 8];
        [middle replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 8];
    } else {
        std::vector<uint32_t> px(W * H, 0xff808080u);
        MTLRegion r = MTLRegionMake2D(0, 0, W, H);
        [before replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 4];
        [now replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 4];
        [middle replaceRegion:r mipmapLevel:0 withBytes:px.data() bytesPerRow:W * 4];
    }
    std::vector<uint32_t> z_f(W * H, 0);
    [way_b replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:z_f.data() bytesPerRow:W * 4];
    [way_n replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:z_f.data() bytesPerRow:W * 4];
    std::vector<uint32_t> empty_splat(MW * MH * 2);
    for (size_t i = 0; i < MW * MH; i++) {
        empty_splat[i * 2] = 0x7bff7bffu;
        empty_splat[i * 2 + 1] = 0;
    }
    MTLRegion mr = MTLRegionMake2D(0, 0, MW, MH);
    [half_b replaceRegion:mr mipmapLevel:0 withBytes:empty_splat.data() bytesPerRow:MW * 8];
    [half_n replaceRegion:mr mipmapLevel:0 withBytes:empty_splat.data() bytesPerRow:MW * 8];
    [moved_b replaceRegion:mr mipmapLevel:0 withBytes:empty_splat.data() bytesPerRow:MW * 8];
    [moved_n replaceRegion:mr mipmapLevel:0 withBytes:empty_splat.data() bytesPerRow:MW * 8];

    const float ts[4] = { 0.25f, 0.33f, 0.67f, 0.75f };
    for (int i = 0; i < 4; i++) {
        float t = ts[i];
        float unit = float(H) / 1080.0f;
        float params[4] = { t, 1.5f * unit, 0.65f, unit };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_shares];
        [e setBuffer:sbuf offset:0 atIndex:0];
        [e setTexture:shares atIndex:0];
        [e dispatchThreads:MTLSizeMake(shares.width, shares.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeTextures];
        [e setComputePipelineState:p_between];
        id<MTLTexture> const all[11] = { before, now, way_b, way_n, half_b, half_n, middle, shares, moved_b, moved_n, out_b };
        for (NSUInteger k = 0; k < 11; k++) [e setTexture:all[k] atIndex:k];
        [e setBytes:params length:sizeof params atIndex:0];
        [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        if (i == 0) {
            [e setComputePipelineState:p_first];
            for (NSUInteger k = 0; k < 11; k++) if (k < 2 || k > 7) [e setTexture:k == 10 ? out_f : all[k] atIndex:k];
            [e setBytes:params length:sizeof params atIndex:0];
            [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        if (hdr) {
            std::vector<__fp16> read(W * H * 4);
            [out_b getBytes:read.data() bytesPerRow:W * 8 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            for (size_t k = 0; k < read.size(); k += 4) {
                for (int c = 0; c < 3; c++) {
                    float v = float(read[k + c]);
                    assert(std::isfinite(v) && std::fabs(v - 0.5f) < 0.02f);
                }
            }
        } else {
            std::vector<uint8_t> read(W * H * 4);
            [out_b getBytes:read.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            for (size_t k = 0; k < read.size(); k += 4) {
                for (int c = 0; c < 3; c++) {
                    assert(std::abs(int(read[k + c]) - 0x80) <= 2);
                }
            }
        }
    }
    printf("redstone-times (%s): rb_shares == rb_shares_neural + rb_between(0.25/0.33/0.67/0.75) + rb_first(0.25) PASS\n", hdr ? "HDR" : "SDR");
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { puts("redstone-times: no Metal device, skipping"); return 0; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q);
        check_variant(dev, q, NO);
        check_variant(dev, q, YES);
        puts("redstone-times: PASS");
    }
    return 0;
}
MM

/usr/bin/clang++ -arch arm64 -mmacosx-version-min=15.0 -std=c++17 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function \
    -I"$ROOT/bridge/metal" -x objective-c++ "$TMP/test_times.mm" \
    -framework Foundation -framework Metal -o "$TMP/test_times"
"$TMP/test_times"
