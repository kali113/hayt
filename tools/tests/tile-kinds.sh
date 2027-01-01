#!/bin/sh
# Verifies tile-kinds.h pass table matching and bit-identical pixels across
# 32x32, 16x16, and 32x16 tile dimensions on live Metal, and that the 16:9
# passes of Apple families 7 and 8 draw the same pixels as with the driver's tiles.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/tile-kinds.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

{
    printf '#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <os/lock.h>\ntypedef unsigned long long u64;\nstatic int gpu_family = 1009;\n'
    sed -nE 's/^    (K_BARRIER|K_PASS|K_END_PASS|K_DRAW|K_DRAW_INDEXED|K_DRAW_MESH|K_DRAW_GEOMETRY|K_INDIRECT|K_QUERY_BEGIN|K_QUERY_END) = ([0-9]+),.*/enum { \1 = \2 };/p' "$ROOT/bridge/metal/bridge-pipelines.h"
    printf '#include "%s"\n' "$ROOT/bridge/metal/tile-kinds.h"
    printf '#include "%s"\n' "$ROOT/bridge/metal/mtl4-pass-metadata.h"
    cat <<'TEST'
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "tile-kinds: %s\n", #x); return 1; } } while (0)
#define HEAD(k, l) ((u64)(k) | (u64)(l) << 16)
int main(void)
{
    @autoreleasepool {
        u64 pass[53] = { 0 };
        CHECK(tile_kinds_safe(1009) && !tile_kinds_safe(1010));
        pass[48] = 48; pass[49] = 30;
        const u64 two[] = { HEAD(K_DRAW, 6), 4, 0, 12, 16, 0, HEAD(K_DRAW, 6), 4, 0, 12, 16, 0, HEAD(K_END_PASS, 1) };
        CHECK(tile_kinds_side(pass, two, 0, 13) == 2);
        pass[0] = 1;
        CHECK(tile_kinds_side(pass, two, 0, 13) == 0);

        // Exhaustive check over every tile_kinds[][] row and out-of-range dimensions.
        for (size_t i = 0; i < sizeof(tile_kinds) / sizeof(*tile_kinds); i++) {
            const uint16_t *row = tile_kinds[i];
            u64 key[53] = { 0 };
            key[48] = row[0]; key[49] = row[1]; key[40] = row[3];
            for (unsigned c = 0; c < row[2]; c++) key[c * 5] = 1;
            const struct tile_draw_counts counts = {
                row[4] ? (1ull << (2 * row[4] - 1)) : 1ull,
                row[5] == 2 ? 1024ull : (row[5] == 1 ? 4ull : 0ull)
            };
            const uint32_t kind = tile_kind_from_draws(key, counts, 0);
            const uint32_t expected = tile_table_side(tile_make_table_key(key, kind));
            CHECK(expected != 0);
            CHECK(m4_cached_tile_side(key, counts) == expected);
            key[48] += 65536;
            CHECK(m4_cached_tile_side(key, counts) == 0);
            key[48] = 0;
            CHECK(m4_cached_tile_side(key, counts) == 0);
            key[48] = row[0]; key[49] = 0;
            CHECK(m4_cached_tile_side(key, counts) == 0);
        }

        // Directed checks for m4_collect_pass_metadata boundary and malformed cases.
        pass[0] = 0; pass[48] = 48; pass[49] = 30;
        const u64 mixed[] = {
            HEAD(K_DRAW, 6), 4, 0, 6, 4096, 0,
            HEAD(K_QUERY_BEGIN, 3), 1, 2,
            HEAD(K_BARRIER, 2), 0,
            HEAD(K_INDIRECT, 17), 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            HEAD(K_END_PASS, 1),
            HEAD(K_DRAW, 6), 0, 0, 6, 1, 0
        };
        struct m4_pass_metadata facts = m4_collect_pass_metadata(mixed, 0, 35, 7, 1);
        CHECK(facts.after == 29 && facts.next_indirect == 8);
        CHECK(facts.barrier == 1 && facts.queries == 1);
        CHECK(facts.table_draws.draws == 2 && facts.table_draws.instances == 4096);
        CHECK((tile_kind_from_draws(pass, facts.table_draws, 0) & ~3u) == (tile_kind(pass, mixed, 0, 35) & ~3u));
        CHECK(m4_cached_tile_side(pass, facts.table_draws) == tile_kinds_side(pass, mixed, 0, 35));

        // Implicit K_PASS terminator stops before the next pass header.
        const u64 implicit_end[] = {
            HEAD(K_DRAW, 6), 4, 0, 6, 1, 0,
            HEAD(K_PASS, 1),
            HEAD(K_BARRIER, 2), 0
        };
        facts = m4_collect_pass_metadata(implicit_end, 0, 9, 3, 1);
        CHECK(facts.after == 6 && facts.next_indirect == 3 && !facts.barrier && !facts.queries);
        CHECK(facts.table_draws.draws == 1 && facts.table_draws.instances == 1);

        // Unterminated stream, zero-length command, and truncated K_INDIRECT.
        facts = m4_collect_pass_metadata(mixed, 0, 28, 7, 1);
        CHECK(facts.after == 28 && facts.next_indirect == 8 && facts.barrier && facts.queries);
        facts = m4_collect_pass_metadata(mixed, 0, 27, 7, 1);
        CHECK(facts.after == 27 && facts.next_indirect == 7 && facts.barrier && facts.queries);
        const u64 zero_len[] = { HEAD(K_DRAW, 6), 4, 0, 6, 1, 0, 0, HEAD(K_BARRIER, 2), 0 };
        facts = m4_collect_pass_metadata(zero_len, 0, 9, 4, 1);
        CHECK(facts.after == 9 && facts.next_indirect == 4 && !facts.barrier && !facts.queries);
        CHECK(facts.table_draws.draws == 1 && facts.table_draws.instances == 1);

        // count_tiles == 0 skips draw/instance accumulation while collecting other metadata.
        facts = m4_collect_pass_metadata(mixed, 0, 35, 7, 0);
        CHECK(facts.after == 29 && facts.next_indirect == 8 && facts.barrier && facts.queries);
        CHECK(facts.table_draws.draws == 0 && facts.table_draws.instances == 0);

        // 10,000-stream randomized differential check against reference scan and tile_kinds_side.
        uint32_t seed = 163;
        const u64 direct[] = { HEAD(K_DRAW, 6), 4, 0, 6, 4096, 0 };
        const u64 indexed[] = { HEAD(K_DRAW_INDEXED, 9), 4, 6, 0, 1, 0, 8192, 0, 0 };
        for (unsigned trial = 0; trial < 10000; trial++) {
            u64 stream[17 * 32 + 2] = { 0 };
            u64 words = 0, next_indirect = 7, draws = 0, instances = 0;
            int queries = 0, barrier = 0;
            for (unsigned command = 0; command < 32; command++) {
                seed = seed * 1664525u + 1013904223u;
                switch (seed >> 29) {
                case 0:
                    memcpy(stream + words, direct, sizeof(direct));
                    draws++; instances += direct[4]; words += 6;
                    break;
                case 1:
                    memcpy(stream + words, indexed, sizeof(indexed));
                    draws++; instances += indexed[6]; words += 9;
                    break;
                case 2:
                    stream[words] = HEAD(K_INDIRECT, 17);
                    draws++; next_indirect++; words += 17;
                    break;
                case 3:
                    stream[words] = HEAD(K_DRAW_MESH, 7);
                    draws++; words += 7;
                    break;
                case 4:
                    stream[words] = HEAD(K_DRAW_GEOMETRY, 8);
                    draws++; words += 8;
                    break;
                case 5:
                    stream[words] = HEAD(K_BARRIER, 2);
                    barrier = 1; words += 2;
                    break;
                case 6:
                    stream[words] = HEAD((trial & 1) ? K_QUERY_BEGIN : K_QUERY_END, 3);
                    queries = 1; words += 3;
                    break;
                default:
                    continue;
                }
            }
            const u64 term_mode = trial % 4;
            u64 total_words = words;
            u64 expected_after = words;
            if (term_mode == 0) {
                stream[words] = HEAD(K_END_PASS, 1);
                total_words = words + 1;
                expected_after = words + 1;
            } else if (term_mode == 1) {
                stream[words] = HEAD(K_PASS, 1);
                total_words = words + 1;
                expected_after = words;
            } else if (term_mode == 2) {
                // Truncated trailing command.
                stream[words] = HEAD(K_INDIRECT, 17);
                total_words = words + 1;
                expected_after = total_words;
            }
            facts = m4_collect_pass_metadata(stream, 0, total_words, 7, 1);
            CHECK(facts.after == expected_after && facts.next_indirect == next_indirect);
            CHECK(facts.queries == queries && facts.barrier == barrier);
            CHECK(facts.table_draws.draws == draws && facts.table_draws.instances == instances);
            const uint16_t *row = tile_kinds[trial % (sizeof(tile_kinds) / sizeof(*tile_kinds))];
            pass[48] = row[0]; pass[49] = row[1]; pass[40] = row[3];
            for (unsigned c = 0; c < 8; c++) pass[c * 5] = c < row[2];
            CHECK(m4_cached_tile_side(pass, facts.table_draws) == tile_kinds_side(pass, stream, 0, total_words));
        }
        // 16:9 passes: by family, size, targets, depth and samples, whichever targets they are and however many draws.
        const u64 wide[3][2] = { {1280, 720}, {1120, 624}, {960, 544} };
        for (int i = 0; i < 3; i++) for (int colors = 0; colors <= 8; colors++) for (int family = 1006; family <= 1010; family++) {
            u64 o[53] = { 0 };
            for (int k = 0; k < colors; k++) o[5 * (7 - k)] = 1;
            o[40] = 1; o[48] = wide[i][0]; o[49] = wide[i][1]; o[50] = 1;
            gpu_family = family;
            const uint32_t want = (family == 1007 || family == 1008) && (colors == 1 || colors == 3 || colors == 6) ? 2 : 0;
            CHECK(tile_kinds_side(o, two, 0, 13) == want && tile_kinds_side(o, two, 12, 13) == want);
            o[50] = 4; CHECK(tile_kinds_side(o, two, 0, 13) == 0); o[50] = 0; CHECK(tile_kinds_side(o, two, 0, 13) == want);
            o[49]++; CHECK(tile_kinds_side(o, two, 0, 13) == 0); o[49]--;
            o[48]--; CHECK(tile_kinds_side(o, two, 0, 13) == 0); o[48]++;
            o[40] = 0; CHECK(tile_kinds_side(o, two, 0, 13) == 0);
        }
        gpu_family = 1009;
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) { puts("tile-kinds: no Metal device, table only"); return 0; }
        NSError *e = nil;
        id<MTLLibrary> l = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; struct O{float4 p[[position]];uint i[[flat]];};"
            "vertex O v(uint v[[vertex_id]],uint i[[instance_id]]){uint h=i*2654435761u;float2 c=float2(h&1023,(h>>10)&1023)/512-1;O o;"
            "o.p=float4(c*float2(1,.1)+float2(v&1,v>>1)*.03,float((h>>20)&255)/256,1);o.i=i;return o;}"
            "fragment uint2 f(O o[[stage_in]]){return uint2(o.i,uint(o.p.x));}" options:nil error:&e];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [l newFunctionWithName:@"v"]; pd.fragmentFunction = [l newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Uint; pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> ps = [d newRenderPipelineStateWithDescriptor:pd error:&e];
        CHECK(ps);
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
        id<MTLCommandQueue> q = [d newCommandQueue];
        id<MTLBuffer> out[3];
        for (int k = 0; k < 3; k++) {
            MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint width:500 height:300 mipmapped:NO];
            t.usage = MTLTextureUsageRenderTarget; t.storageMode = MTLStorageModePrivate;
            id<MTLTexture> c = [d newTextureWithDescriptor:t];
            t.pixelFormat = MTLPixelFormatDepth32Float;
            MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor new];
            p.colorAttachments[0].texture = c; p.colorAttachments[0].loadAction = MTLLoadActionClear; p.colorAttachments[0].storeAction = MTLStoreActionStore;
            p.depthAttachment.texture = [d newTextureWithDescriptor:t]; p.depthAttachment.loadAction = MTLLoadActionClear; p.depthAttachment.clearDepth = 1;
            tile_set(p, (uint32_t)k + 1);
            CHECK(p.tileWidth == (k == 1 ? 16 : 32) && p.tileHeight == (k ? 16 : 32));
            id<MTLCommandBuffer> b = [q commandBuffer];
            id<MTLRenderCommandEncoder> r = [b renderCommandEncoderWithDescriptor:p];
            [r setRenderPipelineState:ps]; [r setDepthStencilState:[d newDepthStencilStateWithDescriptor:dd]];
            [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:20000];
            [r endEncoding];
            out[k] = [d newBufferWithLength:500 * 300 * 8 options:0];
            id<MTLBlitCommandEncoder> x = [b blitCommandEncoder];
            [x copyFromTexture:c sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(500, 300, 1)
                      toBuffer:out[k] destinationOffset:0 destinationBytesPerRow:4000 destinationBytesPerImage:1200000];
            [x endEncoding]; [b commit]; [b waitUntilCompleted];
            CHECK(!b.error);
        }
        u64 drawn = 0; for (int i = 0; i < 150000; i++) drawn += ((u64 *)out[0].contents)[i] != 0;
        CHECK(drawn > 5000);
        CHECK(!memcmp(out[0].contents, out[1].contents, 1200000));
        CHECK(!memcmp(out[0].contents, out[2].contents, 1200000));
        // The same picture in the 16:9 kinds: 6, 1 and 3 targets with depth, the driver's own tiles against 16x16.
        const int targets[3] = { 6, 1, 3 };
        for (int s = 0; s < 3; s++) for (int n = 0; n < 3; n++) {
            const NSUInteger W = wide[s][0], H = wide[s][1], row = W * 4, size = row * H;
            NSMutableString *src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal; struct O{float4 p[[position]];uint i[[flat]];};"
                "vertex O v(uint v[[vertex_id]],uint i[[instance_id]]){uint h=i*2654435761u;float2 c=float2(h&1023,(h>>10)&1023)/512-1;O o;"
                "o.p=float4(c+float2(v&1,v>>1)*.05,float((h>>20)&255)/256,1);o.i=i;return o;} struct F{"];
            for (int k = 0; k < targets[n]; k++) [src appendFormat:@"uint c%d[[color(%d)]];", k, k];
            [src appendString:@"}; fragment F f(O o[[stage_in]]){F r;"];
            for (int k = 0; k < targets[n]; k++) [src appendFormat:@"r.c%d=(o.i+1)*%du+uint(o.p.x);", k, 2 * k + 1];
            [src appendString:@"return r;}"];
            id<MTLLibrary> wl = [d newLibraryWithSource:src options:nil error:&e];
            CHECK(wl);
            MTLRenderPipelineDescriptor *wp = [MTLRenderPipelineDescriptor new];
            wp.vertexFunction = [wl newFunctionWithName:@"v"]; wp.fragmentFunction = [wl newFunctionWithName:@"f"];
            wp.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            for (int k = 0; k < targets[n]; k++) wp.colorAttachments[k].pixelFormat = MTLPixelFormatR32Uint;
            id<MTLRenderPipelineState> ws = [d newRenderPipelineStateWithDescriptor:wp error:&e];
            CHECK(ws);
            id<MTLBuffer> got[2];
            for (int k = 0; k < 2; k++) {
                MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:W height:H mipmapped:NO];
                t.usage = MTLTextureUsageRenderTarget; t.storageMode = MTLStorageModePrivate;
                MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor new];
                for (int c = 0; c < targets[n]; c++) {
                    p.colorAttachments[c].texture = [d newTextureWithDescriptor:t];
                    p.colorAttachments[c].loadAction = MTLLoadActionClear; p.colorAttachments[c].storeAction = MTLStoreActionStore;
                }
                t.pixelFormat = MTLPixelFormatDepth32Float;
                p.depthAttachment.texture = [d newTextureWithDescriptor:t]; p.depthAttachment.loadAction = MTLLoadActionClear; p.depthAttachment.clearDepth = 1;
                tile_set(p, k ? 2 : 0);
                id<MTLCommandBuffer> b = [q commandBuffer];
                id<MTLRenderCommandEncoder> r = [b renderCommandEncoderWithDescriptor:p];
                [r setRenderPipelineState:ws]; [r setDepthStencilState:[d newDepthStencilStateWithDescriptor:dd]];
                [r drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:20000];
                [r endEncoding];
                got[k] = [d newBufferWithLength:size * targets[n] options:0];
                id<MTLBlitCommandEncoder> x = [b blitCommandEncoder];
                for (int c = 0; c < targets[n]; c++)
                    [x copyFromTexture:p.colorAttachments[c].texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                              toBuffer:got[k] destinationOffset:size * c destinationBytesPerRow:row destinationBytesPerImage:size];
                [x endEncoding]; [b commit]; [b waitUntilCompleted];
                CHECK(!b.error);
            }
            NSUInteger set = 0; for (NSUInteger i = 0; i < W * H; i++) set += ((uint32_t *)got[0].contents)[i] != 0;
            CHECK(set > W * H / 4);
            CHECK(!memcmp(got[0].contents, got[1].contents, size * targets[n]));
        }
        printf("tile-kinds: PASS (%llu pixels bit-exact across 32x32, 16x16, 32x16)\n", drawn);
    }
    return 0;
}
TEST
} > "$TMP/test.m"
/usr/bin/clang -fobjc-arc -Wall -Wextra -Werror -Wno-unused-function -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
HAYT_METAL_TILE_KINDS=1 MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" "$TMP/test"
