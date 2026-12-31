#!/bin/sh
# Live host test for native MTLSamplerDescriptor.lodBias (HAYT_METAL_NATIVE_LOD_BIAS=1)
# and host_flags bit 2 (HOST_NATIVE_LOD_BIAS) reporting. HardwarePolicy turns the setting on for
# Apple 9 and 10 with macOS 26+, so there the bias must really move the mip the GPU samples: a chip that takes
# the descriptor and still reads mip 0 fails here. Other hosts say loudly what was not checked.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-lod-bias.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct sampler_args /p' \
        "$ROOT/bridge/metal/bridge-config.h" "$ROOT/bridge/metal/bridge-preamble.h" \
        "$ROOT/bridge/metal/bridge-present.h" "$ROOT/bridge/metal/bridge-resources.h"
    cat <<'OBJC'
static u64 f32_bits(float v) { uint32_t u = 0; memcpy(&u, &v, 4); return (u64)u; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        int expect_native = atoi(argv[2]);
        id<MTLDevice> probe = MTLCreateSystemDefaultDevice();
        if (!probe || ![probe supportsFamily:MTLGPUFamilyApple7]) {
            printf("sampler-lod-bias (%s): SKIPPED, NOT CHECKED: no Apple silicon GPU here (virtual or headless Mac)\n",
                expect_native ? "on" : "off");
            return 0;
        }
        if (expect_native) {
            int have = 0;
            if (@available(macOS 26.0, *)) have = [probe supportsFamily:MTLGPUFamilyApple9];
            if (!have) {
                printf("sampler-lod-bias (on): SKIPPED, NOT CHECKED: %s; the setting is on only for Apple 9+ with macOS 26+\n",
                    probe.name.UTF8String);
                return 0;
            }
        }
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 3; }
        uint32_t (**calls)(void *) = dlsym(lib, "__wine_unix_call_funcs");
        if (!calls) return 4;

        _Atomic u64 comp = 0, errs = 0, gpu_ns = 0;
        struct init_args ia;
        memset(&ia, 0, sizeof(ia));
        ia.abi = ABI;
        ia.completion = (u64)(uintptr_t)&comp;
        ia.errors = (u64)(uintptr_t)&errs;
        ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
        if (calls[0](&ia) || !ia.ok) { fprintf(stderr, "init failed: %s\n", ia.err); return 5; }
        int got_native = (ia.host_flags & 4ull) != 0;
        if (got_native != expect_native) {
            fprintf(stderr, "host_flags native_lod_bias=%d != expected %d (host_flags=0x%llx)\n",
                got_native, expect_native, ia.host_flags);
            return 6;
        }
        if (!expect_native) {
            printf("sampler-lod-bias (off): PASS\n");
            return 0;
        }

        // Create two samplers via entry 10: lod_bias=0.0 and lod_bias=+2.0.
        struct sampler_args s0 = { .min = 0, .mag = 0, .mip = 1, .lod_min = f32_bits(0.0f), .lod_max = f32_bits(16.0f), .lod_bias = f32_bits(0.0f), .normalized = 1 };
        struct sampler_args s1 = s0;
        s1.lod_bias = f32_bits(2.0f);
        if (calls[10](&s0) || !s0.ok || !s0.handle || calls[10](&s1) || !s1.ok || !s1.handle) {
            fprintf(stderr, "make_sampler failed\n");
            return 7;
        }

        // Render a 3-mip texture (mip0=red, mip1=green, mip2=blue) using the exact sampler objects created by the bridge.
        id<MTLSamplerState> samp0 = (__bridge id<MTLSamplerState>)(void *)(uintptr_t)s0.handle;
        id<MTLSamplerState> samp1 = (__bridge id<MTLSamplerState>)(void *)(uintptr_t)s1.handle;
        id<MTLDevice> dev = samp0.device;
        NSError *err = nil;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:YES];
        td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        uint8_t m0[4*4*4], m1[2*2*4], m2[4];
        for (int i = 0; i < 16; i++) { m0[i*4+0]=255; m0[i*4+1]=0; m0[i*4+2]=0; m0[i*4+3]=255; }
        for (int i = 0; i < 4; i++)  { m1[i*4+0]=0; m1[i*4+1]=255; m1[i*4+2]=0; m1[i*4+3]=255; }
        m2[0]=0; m2[1]=0; m2[2]=255; m2[3]=255;
        [tex replaceRegion:MTLRegionMake2D(0,0,4,4) mipmapLevel:0 withBytes:m0 bytesPerRow:16];
        [tex replaceRegion:MTLRegionMake2D(0,0,2,2) mipmapLevel:1 withBytes:m1 bytesPerRow:8];
        [tex replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:2 withBytes:m2 bytesPerRow:4];

        NSString *src =
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "vertex float4 vmain(uint id [[vertex_id]]) {\n"
             "  float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n"
             "  return float4(p[id], 0, 1);\n"
             "}\n"
             "fragment float4 fmain(float4 pos [[position]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
             "  return t.sample(s, pos.xy / 4.0);\n"
             "}\n";
        id<MTLLibrary> mlib = [dev newLibraryWithSource:src options:nil error:&err];
        MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
        rpd.vertexFunction = [mlib newFunctionWithName:@"vmain"];
        rpd.fragmentFunction = [mlib newFunctionWithName:@"fmain"];
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];

        MTLTextureDescriptor *rt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
        rt.usage = MTLTextureUsageRenderTarget; rt.storageMode = MTLStorageModeShared;
        id<MTLTexture> out0 = [dev newTextureWithDescriptor:rt];
        id<MTLTexture> out1 = [dev newTextureWithDescriptor:rt];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        for (int k = 0; k < 2; k++) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = k ? out1 : out0;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pso];
            [enc setFragmentTexture:tex atIndex:0];
            [enc setFragmentSamplerState:(k ? samp1 : samp0) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        [cb commit]; [cb waitUntilCompleted];
        uint8_t px0[4] = {0}, px1[4] = {0};
        [out0 getBytes:px0 bytesPerRow:16 fromRegion:MTLRegionMake2D(1,1,1,1) mipmapLevel:0];
        [out1 getBytes:px1 bytesPerRow:16 fromRegion:MTLRegionMake2D(1,1,1,1) mipmapLevel:0];
        if (px0[0] != 255 || px0[2] != 0 || px1[0] != 0 || px1[2] != 255) {
            fprintf(stderr, "unexpected mip sample: bias0=(%u,%u,%u) bias2=(%u,%u,%u)\n",
                px0[0], px0[1], px0[2], px1[0], px1[1], px1[2]);
            return 8;
        }

        // Gradient samples: does the hardware apply the sampler's bias to them? Host flag bit 3 says no, and then the
        // shader adds it; if the two disagree, those samples get the bias twice or never.
        MTLTextureDescriptor *gd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:16 height:16 mipmapped:YES];
        gd.usage = MTLTextureUsageShaderRead; gd.storageMode = MTLStorageModeShared;
        id<MTLTexture> levels = [dev newTextureWithDescriptor:gd];
        for (NSUInteger l = 0; l < 5; l++) {
            uint8_t v[256];
            memset(v, (int)(l * 50), sizeof(v));
            [levels replaceRegion:MTLRegionMake2D(0, 0, 16 >> l, 16 >> l) mipmapLevel:l withBytes:v bytesPerRow:16 >> l];
        }
        id<MTLLibrary> glib = [dev newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "kernel void grad(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *out [[buffer(0)]]) {\n"
             "  *out = t.sample(s, float2(0.5), gradient2d(float2(0.25, 0), float2(0, 0.25))).x * 255.0 / 50.0;\n"
             "}\n" options:nil error:&err];
        id<MTLComputePipelineState> gpso = [dev newComputePipelineStateWithFunction:[glib newFunctionWithName:@"grad"] error:&err];
        if (!gpso) { fprintf(stderr, "gradient kernel failed: %s\n", err.description.UTF8String); return 9; }
        int skips = (ia.host_flags & 8ull) != 0, wrong = 0;
        const float biases[3] = { 0.0f, -0.75f, 1.0f };
        for (int k = 0; k < 3; k++) {
            struct sampler_args g = s0;
            g.min = g.mag = 1; g.mip = 2;
            g.lod_bias = f32_bits(biases[k]);
            if (calls[10](&g) || !g.ok) { fprintf(stderr, "make_sampler failed\n"); return 7; }
            id<MTLBuffer> o = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> gcb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ge = [gcb computeCommandEncoder];
            [ge setComputePipelineState:gpso];
            [ge setTexture:levels atIndex:0];
            [ge setSamplerState:(__bridge id<MTLSamplerState>)(void *)(uintptr_t)g.handle atIndex:0];
            [ge setBuffer:o offset:0 atIndex:0];
            [ge dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [ge endEncoding];
            [gcb commit]; [gcb waitUntilCompleted];
            float got = *(float *)o.contents, want = 2.0f + (skips ? 0.0f : biases[k]);
            printf("sampler-lod-bias: gradient for level 2, bias %+.2f: level %.2f, expected %.2f\n", biases[k], got, want);
            if (!(got > want - 0.1f && got < want + 0.1f)) wrong = 1;
            struct release_args rg = { .handle = g.handle };
            calls[5](&rg);
        }
        if (wrong) {
            fprintf(stderr, "gradient samples and host flag bit 3 (%d) disagree: fix the rule in bridge-init.h\n", skips);
            return 10;
        }
        struct release_args r0 = { .handle = s0.handle }, r1 = { .handle = s1.handle };
        calls[5](&r0); calls[5](&r1);
        printf("sampler-lod-bias (on): PASS (bias0=RED mip0, bias+2=BLUE mip2)\n");
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -x objective-c "$TMP/test.m" -o "$TMP/test"

MTL_DEBUG_LAYER=1 HAYT_METAL_NATIVE_LOD_BIAS=1 HAYT_METAL_NO_CACHE=1 \
    "$TMP/test" "$DYLIB" 1
MTL_DEBUG_LAYER=1 HAYT_METAL_NATIVE_LOD_BIAS=0 HAYT_METAL_NO_CACHE=1 \
    "$TMP/test" "$DYLIB" 0
