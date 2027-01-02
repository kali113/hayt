// HUD protection and color-format conversion for AMD Redstone frame generation.
// Reuses Hayt's scene/cover capture (fg-scene.h) and learnt-HUD kernels (wmHudSeen / wmHudIs from fg-settle-source.h).
#pragma once
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fg-settle-source.h"

enum { RS_HUD_READY_FRAMES = 8 };

typedef enum {
    RS_HUD_UNKNOWN = -1,
    RS_HUD_LEARNT,
    RS_HUD_LAYER,
    RS_HUD_PLANE,
} RsHudMode;

typedef struct {
    uint32_t w, h, outW, outH;
    float sx, sy;
    uint32_t reverse, flags;
    float f, invF, pixelAspect, pad;
} RsHudLearnParams;

typedef struct {
    uint32_t w, h, pq, tw;
} RsHudPutParams;

typedef struct {
    id<MTLComputePipelineState> copy_f;
    id<MTLComputePipelineState> put_layer_f;
    id<MTLComputePipelineState> put_layer_h;
    id<MTLComputePipelineState> put_learnt_f;
    id<MTLComputePipelineState> put_learnt_h;
    id<MTLComputePipelineState> hud_seen;
    id<MTLComputePipelineState> hud_is;
    int tried;
    int ok;
    // Learnt HUD state for this output size (8x8 tiles, packed_float3 = 12 bytes/tile).
    id<MTLBuffer> tiles;
    id<MTLFence> fence;
    uint64_t tw, th;
    uint32_t frames;
    int fresh;
} RsHudState;

static inline BOOL rs_hud_mode_changed(RsHudState *s, RsHudMode previous, RsHudMode current)
{
    if (previous == current) return NO;
    if (current == RS_HUD_PLANE && s->tiles) {
        // Clear the old mask when a composited picture next needs learning.
        s->frames = 0;
        s->fresh = 1;
    }
    return previous != RS_HUD_UNKNOWN;
}

static inline MTLPixelFormat rs_hud_net_format(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatRGBA16Float:
        return fmt;
    case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatBGRA8Unorm_sRGB:
        return MTLPixelFormatRGBA16Float;
    default:
        return MTLPixelFormatInvalid;
    }
}

static inline int rs_hud_format_is_f16(MTLPixelFormat fmt)
{
    return fmt == MTLPixelFormatRGBA16Float;
}

static NSString *const RS_HUD_PREAMBLE =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"constexpr sampler near5(coord::pixel, filter::linear, address::clamp_to_edge);\n"
    @"struct MotionParams {\n"
    @"    uint w, h, outW, outH;\n"
    @"    float sx, sy;\n"
    @"    uint reverse, flags;\n"
    @"    float f, invF, pixelAspect, pad;\n"
    @"};\n"
    @"struct RsHudPutParams { uint w, h, pq, tw; };\n"
    @"inline uint2 bound(float2 p, constant MotionParams &a) { return uint2(clamp(p, 0.0f, float2(a.w - 1u, a.h - 1u))); }\n"
    @"inline float2 velocity(texture2d<float, access::read> m, uint2 p, constant MotionParams &a)\n"
    @"{\n"
    @"    float2 v = m.read(p).xy * float2(a.sx, a.sy);\n"
    @"    return all(isfinite(v)) && all(abs(v) <= float2(a.w, a.h)) ? v : float2(0);\n"
    @"}\n"
    @"inline float3 rsPqToLight(float3 v) { v = pow(max(v, 0.0f), 1.0f / 78.84375f); return pow(max(v - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * v), 1.0f / 0.1593017578125f); }\n"
    @"inline float3 rsLightToPq(float3 v) { v = pow(clamp(v, 0.0f, 1.0f), 0.1593017578125f); return pow((0.8359375f + 18.8515625f * v) / (1.0f + 18.6875f * v), 78.84375f); }\n"
    @"kernel void rs_copy_color(texture2d<float, access::read> src [[texture(0)]],\n"
    @"                          texture2d<float, access::write> dst [[texture(1)]],\n"
    @"                          constant RsHudPutParams &p [[buffer(0)]],\n"
    @"                          uint2 at [[thread_position_in_grid]])\n"
    @"{\n"
    @"    if (at.x >= p.w || at.y >= p.h) return;\n"
    @"    dst.write(src.read(at), at);\n"
    @"}\n"
    @"kernel void rs_hud_put_layer_f(texture2d<float, access::read> made [[texture(0)]],\n"
    @"                               texture2d<float, access::read> real_hud [[texture(1)]],\n"
    @"                               texture2d<float, access::read> scene_cur [[texture(2)]],\n"
    @"                               texture2d<float, access::read> cover [[texture(3)]],\n"
    @"                               texture2d<float, access::write> dst [[texture(4)]],\n"
    @"                               constant RsHudPutParams &p [[buffer(0)]],\n"
    @"                               uint2 at [[thread_position_in_grid]])\n"
    @"{\n"
    @"    if (at.x >= p.w || at.y >= p.h) return;\n"
    @"    float over = cover.read(at).r;\n"
    @"    if (over >= 0.996f) { dst.write(real_hud.read(at), at); return; }\n"
    @"    float4 m = made.read(at);\n"
    @"    float4 r = real_hud.read(at);\n"
    @"    float4 c = scene_cur.read(at);\n"
    @"    float3 rgb;\n"
    @"    if (p.pq != 0u && over > 0.004f) {\n"
    @"        float3 l = rsPqToLight(r.rgb) + (1.0f - over) * (rsPqToLight(m.rgb) - rsPqToLight(c.rgb));\n"
    @"        rgb = rsLightToPq(max(l, 0.0f));\n"
    @"    } else {\n"
    @"        rgb = clamp(r.rgb + (1.0f - over) * (m.rgb - c.rgb), 0.0f, 1.0f);\n"
    @"    }\n"
    @"    dst.write(float4(rgb, r.a), at);\n"
    @"}\n"
    @"kernel void rs_hud_put_layer_h(texture2d<half, access::read> made [[texture(0)]],\n"
    @"                               texture2d<half, access::read> real_hud [[texture(1)]],\n"
    @"                               texture2d<half, access::read> scene_cur [[texture(2)]],\n"
    @"                               texture2d<float, access::read> cover [[texture(3)]],\n"
    @"                               texture2d<half, access::write> dst [[texture(4)]],\n"
    @"                               constant RsHudPutParams &p [[buffer(0)]],\n"
    @"                               uint2 at [[thread_position_in_grid]])\n"
    @"{\n"
    @"    if (at.x >= p.w || at.y >= p.h) return;\n"
    @"    float over = cover.read(at).r;\n"
    @"    if (over >= 0.996f) { dst.write(real_hud.read(at), at); return; }\n"
    @"    half4 mh = made.read(at);\n"
    @"    half4 rh = real_hud.read(at);\n"
    @"    float3 m = float3(mh.rgb), r = float3(rh.rgb), c = float3(scene_cur.read(at).rgb);\n"
    @"    float3 rgb = (p.pq != 0u && over > 0.004f)\n"
    @"        ? rsLightToPq(max(rsPqToLight(r) + (1.0f - over) * (rsPqToLight(m) - rsPqToLight(c)), 0.0f))\n"
    @"        : clamp(r + (1.0f - over) * (m - c), 0.0f, 1.0f);\n"
    @"    dst.write(half4(half3(rgb), rh.a), at);\n"
    @"}\n"
    @"kernel void rs_hud_put_learnt_f(texture2d<float, access::read> made [[texture(0)]],\n"
    @"                                texture2d<float, access::read> real_hud [[texture(1)]],\n"
    @"                                texture2d<float, access::write> dst [[texture(2)]],\n"
    @"                                device const packed_float3 *seen [[buffer(0)]],\n"
    @"                                constant RsHudPutParams &p [[buffer(1)]],\n"
    @"                                uint2 at [[thread_position_in_grid]])\n"
    @"{\n"
    @"    if (at.x >= p.w || at.y >= p.h) return;\n"
    @"    uint idx = (at.y >> 3) * p.tw + (at.x >> 3);\n"
    @"    if (seen[idx][2] > 0.5f) { dst.write(real_hud.read(at), at); return; }\n"
    @"    dst.write(made.read(at), at);\n"
    @"}\n"
    @"kernel void rs_hud_put_learnt_h(texture2d<half, access::read> made [[texture(0)]],\n"
    @"                                texture2d<half, access::read> real_hud [[texture(1)]],\n"
    @"                                texture2d<half, access::write> dst [[texture(2)]],\n"
    @"                                device const packed_float3 *seen [[buffer(0)]],\n"
    @"                                constant RsHudPutParams &p [[buffer(1)]],\n"
    @"                                uint2 at [[thread_position_in_grid]])\n"
    @"{\n"
    @"    if (at.x >= p.w || at.y >= p.h) return;\n"
    @"    uint idx = (at.y >> 3) * p.tw + (at.x >> 3);\n"
    @"    if (seen[idx][2] > 0.5f) { dst.write(real_hud.read(at), at); return; }\n"
    @"    dst.write(made.read(at), at);\n"
    @"}\n";

static inline int rs_hud_init(RsHudState *s, id<MTLDevice> dev)
{
    if (!s || !dev) return 0;
    if (s->tried) return s->ok;
    s->tried = 1;
    // Slice wmHudSeen + wmHudIs directly out of fg-settle-source.h so there is one source of truth.
    NSRange start = [FG_SETTLE_SOURCE rangeOfString:@"kernel void wmHudSeen"];
    NSRange end = [FG_SETTLE_SOURCE rangeOfString:@"// A scene without its HUD"];
    if (start.location == NSNotFound || end.location == NSNotFound || end.location <= start.location) {
        fprintf(stderr, "hayt_metal: Redstone HUD: failed to locate wmHudSeen/wmHudIs in fg-settle-source.h\n");
        return 0;
    }
    NSString *learn_src = [FG_SETTLE_SOURCE substringWithRange:NSMakeRange(start.location, end.location - start.location)];
    NSString *full_src = [RS_HUD_PREAMBLE stringByAppendingString:learn_src];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:full_src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "hayt_metal: Redstone HUD compile failed: %s\n", err.localizedDescription.UTF8String ?: "?");
        return 0;
    }
    id<MTLFunction> fn;
#define RS_HUD_PSO(field, name) do { \
    fn = [lib newFunctionWithName:@name]; \
    s->field = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil; \
    if (!s->field) { fprintf(stderr, "hayt_metal: Redstone HUD kernel %s failed: %s\n", name, err.localizedDescription.UTF8String ?: "?"); return 0; } \
} while (0)
    RS_HUD_PSO(copy_f, "rs_copy_color");
    RS_HUD_PSO(put_layer_f, "rs_hud_put_layer_f");
    RS_HUD_PSO(put_layer_h, "rs_hud_put_layer_h");
    RS_HUD_PSO(put_learnt_f, "rs_hud_put_learnt_f");
    RS_HUD_PSO(put_learnt_h, "rs_hud_put_learnt_h");
    RS_HUD_PSO(hud_seen, "wmHudSeen");
    RS_HUD_PSO(hud_is, "wmHudIs");
#undef RS_HUD_PSO
    s->fence = [dev newFence];
    s->ok = (s->fence != nil);
    return s->ok;
}

static inline int rs_hud_ensure_tiles(RsHudState *s, id<MTLDevice> dev, uint64_t outW, uint64_t outH)
{
    if (!s || !dev || !outW || !outH) return 0;
    if (s->tiles && s->tw == outW && s->th == outH) return 1;
    uint64_t tiles = ((outW + 7u) / 8u) * ((outH + 7u) / 8u);
    s->tiles = [dev newBufferWithLength:(NSUInteger)(tiles * 12u) options:MTLResourceStorageModePrivate];
    if (!s->tiles) return 0;
    s->tw = outW;
    s->th = outH;
    s->frames = 0;
    s->fresh = 1;
    return 1;
}

static inline void rs_hud_encode_copy(
    RsHudState *s, id<MTLCommandBuffer> cb, id<MTLFence> fence, id<MTLTexture> src, id<MTLTexture> dst)
{
    if (!s || !s->ok || !cb || !src || !dst) return;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return;
    if (fence) [e waitForFence:fence];
    RsHudPutParams p = { (uint32_t)dst.width, (uint32_t)dst.height, 0, 0 };
    [e setComputePipelineState:s->copy_f];
    [e setTexture:src atIndex:0];
    [e setTexture:dst atIndex:1];
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e dispatchThreads:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if (fence) [e updateFence:fence];
    [e endEncoding];
}

// Updates wmHudSeen/wmHudIs from the real pair (cur_hud, prev_hud) and motion (pixel units at render size).
static inline int rs_hud_encode_learn(
    RsHudState *s, id<MTLCommandBuffer> cb, id<MTLFence> fence, id<MTLTexture> cur_hud, id<MTLTexture> prev_hud,
    id<MTLTexture> motion_px, int reset)
{
    if (!s || !s->ok || !cb || !cur_hud || !prev_hud || !motion_px) return 0;
    if (!rs_hud_ensure_tiles(s, cb.device, cur_hud.width, cur_hud.height)) return 0;
    if (s->fresh) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;
        if (fence) [blit waitForFence:fence];
        [blit fillBuffer:s->tiles range:NSMakeRange(0, s->tiles.length) value:0];
        if (fence) [blit updateFence:fence];
        [blit endEncoding];
        s->fresh = 0;
    }
    if (reset) return s->frames >= RS_HUD_READY_FRAMES;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return 0;
    if (fence) [e waitForFence:fence];
    RsHudLearnParams lp = {
        (uint32_t)motion_px.width, (uint32_t)motion_px.height,
        (uint32_t)cur_hud.width, (uint32_t)cur_hud.height,
        1.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f, 0.0f
    };
    MTLSize tiles = MTLSizeMake((cur_hud.width + 7u) / 8u, (cur_hud.height + 7u) / 8u, 1);
    MTLSize eight = MTLSizeMake(8, 8, 1);
    [e setTexture:motion_px atIndex:1];
    [e setTexture:cur_hud atIndex:2];
    [e setTexture:prev_hud atIndex:3];
    [e setBytes:&lp length:sizeof(lp) atIndex:1];
    [e setBuffer:s->tiles offset:0 atIndex:6];
    [e setComputePipelineState:s->hud_seen];
    [e dispatchThreads:tiles threadsPerThreadgroup:eight];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:s->hud_is];
    [e dispatchThreads:tiles threadsPerThreadgroup:eight];
    if (fence) [e updateFence:fence];
    [e endEncoding];
    if (s->frames < RS_HUD_READY_FRAMES) s->frames++;
    return s->frames >= RS_HUD_READY_FRAMES;
}

static inline void rs_hud_encode_put_layer(
    RsHudState *s, id<MTLCommandBuffer> cb, id<MTLFence> fence, id<MTLTexture> made, id<MTLTexture> real_hud,
    id<MTLTexture> scene_cur, id<MTLTexture> cover, id<MTLTexture> dst, int pq)
{
    if (!s || !s->ok || !cb || !made || !real_hud || !scene_cur || !cover || !dst) return;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return;
    if (fence) [e waitForFence:fence];
    RsHudPutParams p = { (uint32_t)dst.width, (uint32_t)dst.height, pq ? 1u : 0u, (uint32_t)((dst.width + 7u) / 8u) };
    int f16 = rs_hud_format_is_f16(dst.pixelFormat) && rs_hud_format_is_f16(made.pixelFormat);
    [e setComputePipelineState:f16 ? s->put_layer_h : s->put_layer_f];
    [e setTexture:made atIndex:0];
    [e setTexture:real_hud atIndex:1];
    [e setTexture:scene_cur atIndex:2];
    [e setTexture:cover atIndex:3];
    [e setTexture:dst atIndex:4];
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e dispatchThreads:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if (fence) [e updateFence:fence];
    [e endEncoding];
}

static inline void rs_hud_encode_put_learnt(
    RsHudState *s, id<MTLCommandBuffer> cb, id<MTLFence> fence, id<MTLTexture> made, id<MTLTexture> real_hud, id<MTLTexture> dst)
{
    if (!s || !s->ok || !cb || !made || !real_hud || !dst || !s->tiles) return;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return;
    if (fence) [e waitForFence:fence];
    RsHudPutParams p = { (uint32_t)dst.width, (uint32_t)dst.height, 0u, (uint32_t)((dst.width + 7u) / 8u) };
    int f16 = rs_hud_format_is_f16(dst.pixelFormat) && rs_hud_format_is_f16(made.pixelFormat);
    [e setComputePipelineState:f16 ? s->put_learnt_h : s->put_learnt_f];
    [e setTexture:made atIndex:0];
    [e setTexture:real_hud atIndex:1];
    [e setTexture:dst atIndex:2];
    [e setBuffer:s->tiles offset:0 atIndex:0];
    [e setBytes:&p length:sizeof(p) atIndex:1];
    [e dispatchThreads:MTLSizeMake(dst.width, dst.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    if (fence) [e updateFence:fence];
    [e endEncoding];
}

static inline void rs_hud_encode_output(
    RsHudState *s, id<MTLCommandBuffer> cb, id<MTLFence> fence, RsHudMode mode, id<MTLTexture> made,
    id<MTLTexture> real_hud, id<MTLTexture> scene_cur, id<MTLTexture> cover, id<MTLTexture> dst, int pq)
{
    if (mode == RS_HUD_LAYER) {
        rs_hud_encode_put_layer(s, cb, fence, made, real_hud, scene_cur, cover, dst, pq);
    } else if (mode == RS_HUD_PLANE) {
        // The presenter blends the separate HUD over the generated scene.
        rs_hud_encode_copy(s, cb, fence, made, dst);
    } else {
        rs_hud_encode_put_learnt(s, cb, fence, made, real_hud, dst);
    }
}
