#!/bin/sh
# Standalone GPU test for AMD Redstone HUD protection (no game required):
#   sh tools/tests/redstone-hud.sh [redstone-folder]
# Tests:
#   Case A: HUD-free scenes + cover layer (SDR RGBA8Unorm & HDR10 RGB10A2Unorm) -> 0 byte diff on opaque HUD pixels.
#   Case B: Baked HUD learnt over 10 frames via wmHudSeen/wmHudIs -> 0 byte diff on opaque HUD pixels in learnt tiles.
#   Case C: Learning phase (before 8 frames) -> shows real picture unchanged (0 byte diff whole frame).
#   Case E: Separate HUD plane -> scene-only output in SDR and HDR10, with a fresh mask on return to learning.
#   Timing: ms per made picture for m5, simd, and simd32, with and without the HUD step.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
folder="${1:-$HOME/Library/Application Support/Hayt/redstone}"
if [ ! -f "$folder/plan.json" ] || [ ! -f "$folder/redstone.json" ]; then
    echo "redstone-hud: skipped ($folder missing; run sh bridge/redstone/install.sh)"
    exit 0
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/redstone-hud.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/test.mm" <<'EOF'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "redstone-net.h"
#include "redstone-hud.h"

static constexpr unsigned W = 1920, H = 1080, RW = 1280, RH = 720;
static constexpr float DX = 18.0f, DY = 6.0f;

static bool in_map(unsigned x, unsigned y) {
    return x >= 64 && x < 256 && y >= 64 && y < 256;
}
static bool in_text(unsigned x, unsigned y) {
    if (x < 640 || x >= 1280 || y < 940 || y >= 1004) return false;
    unsigned gx = (x - 640) % 24, gy = (y - 940) % 16;
    return gx < 14 && gy < 12;
}
static bool in_hud_solid(unsigned x, unsigned y) {
    return in_map(x, y) || in_text(x, y);
}
static uint32_t bg_rgba(unsigned x, unsigned y, int frame) {
    int sx = int(x) - frame * int(DX);
    int sy = int(y) - frame * int(DY);
    unsigned cx = unsigned(((sx % 256) + 256) % 256);
    unsigned cy = unsigned(((sy % 256) + 256) % 256);
    uint8_t r = uint8_t((cx * 3u + cy) & 255u);
    uint8_t g = uint8_t(((cx ^ cy) * 2u + 40u) & 255u);
    uint8_t b = uint8_t((cy * 5u + cx / 2u) & 255u);
    return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | 0xff000000u;
}
static uint32_t hud_rgba(unsigned x, unsigned y) {
    if (in_map(x, y)) {
        if (x < 72 || x >= 248 || y < 72 || y >= 248) return 0xff20d0ffu;
        if (((x - 64) % 32) < 3 || ((y - 64) % 32) < 3) return 0xfff0f0f0u;
        return 0xff304828u;
    }
    if (in_text(x, y)) return 0xff10ff80u;
    return 0;
}
static uint32_t pack_rgb10a2(uint32_t rgba) {
    uint32_t r = ((rgba & 255u) * 1023u + 127u) / 255u;
    uint32_t g = (((rgba >> 8) & 255u) * 1023u + 127u) / 255u;
    uint32_t b = (((rgba >> 16) & 255u) * 1023u + 127u) / 255u;
    return r | (g << 10) | (b << 20) | (3u << 30);
}

static id<MTLTexture> make_tex(id<MTLDevice> dev, MTLPixelFormat fmt, unsigned w, unsigned h, MTLTextureUsage u, MTLStorageMode m) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    d.usage = u;
    d.storageMode = m;
    return [dev newTextureWithDescriptor:d];
}

static void fill_scene_and_hud(std::vector<uint32_t> &scene, std::vector<uint32_t> &with_hud,
                               std::vector<uint8_t> &cover, int frame, bool hdr10) {
    scene.resize(W * H);
    with_hud.resize(W * H);
    cover.resize(W * H);
    for (unsigned y = 0; y < H; y++) {
        for (unsigned x = 0; x < W; x++) {
            size_t i = size_t(y) * W + x;
            uint32_t bg = bg_rgba(x, y, frame);
            bool solid = in_hud_solid(x, y);
            uint32_t fg = solid ? hud_rgba(x, y) : bg;
            scene[i] = hdr10 ? pack_rgb10a2(bg) : bg;
            with_hud[i] = hdr10 ? pack_rgb10a2(fg) : fg;
            cover[i] = solid ? 255u : 0u;
        }
    }
}

static void fill_motion_depth(id<MTLTexture> depth, id<MTLTexture> motion) {
    std::vector<float> d(RW * RH, 0.5f);
    [depth replaceRegion:MTLRegionMake2D(0, 0, RW, RH) mipmapLevel:0 withBytes:d.data() bytesPerRow:RW * 4];
    float vx = -DX * (float(RW) / float(W));
    float vy = -DY * (float(RH) / float(H));
    __fp16 hx = __fp16(vx), hy = __fp16(vy);
    uint16_t ux, uy;
    memcpy(&ux, &hx, 2);
    memcpy(&uy, &hy, 2);
    uint32_t pair = uint32_t(ux) | (uint32_t(uy) << 16);
    std::vector<uint32_t> m(RW * RH, pair);
    [motion replaceRegion:MTLRegionMake2D(0, 0, RW, RH) mipmapLevel:0 withBytes:m.data() bytesPerRow:RW * 4];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        NSString *folder = @(argv[1]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "redstone-hud: no GPU\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        RsHudState hud = {};
        if (!rs_hud_init(&hud, dev)) { fprintf(stderr, "redstone-hud: rs_hud_init failed\n"); return 1; }
        const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

        id<MTLTexture> depth = make_tex(dev, MTLPixelFormatR32Float, RW, RH, rw, MTLStorageModeShared);
        id<MTLTexture> motion = make_tex(dev, MTLPixelFormatRG16Float, RW, RH, rw, MTLStorageModeShared);
        fill_motion_depth(depth, motion);

        std::vector<uint32_t> scene0, hud0, scene1, hud1, out_cpu(W * H);
        std::vector<uint8_t> cover;
        fill_scene_and_hud(scene0, hud0, cover, 0, false);
        fill_scene_and_hud(scene1, hud1, cover, 1, false);

        id<MTLTexture> t_sc0 = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
        id<MTLTexture> t_sc1 = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
        id<MTLTexture> t_hud0 = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
        id<MTLTexture> t_hud1 = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
        id<MTLTexture> t_cov = make_tex(dev, MTLPixelFormatR8Unorm, W, H, rw, MTLStorageModeShared);
        id<MTLTexture> t_made = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModePrivate);
        id<MTLTexture> t_final = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
        [t_sc0 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:scene0.data() bytesPerRow:W * 4];
        [t_sc1 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:scene1.data() bytesPerRow:W * 4];
        [t_hud0 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hud0.data() bytesPerRow:W * 4];
        [t_hud1 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hud1.data() bytesPerRow:W * 4];
        [t_cov replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:cover.data() bytesPerRow:W];

        char why[400] = "";
        RSFrame f = rs_frame();
        f.motion_scale[0] = 1.0f; f.motion_scale[1] = 1.0f;

        // ---- Case A (SDR, layer + cover) ----
        RSNet *net_sdr = rs_open(dev, folder, MTLPixelFormatRGBA8Unorm, { W, H, RW, RH }, nullptr, why, sizeof why);
        if (!net_sdr) { fprintf(stderr, "redstone-hud: rs_open SDR failed: %s\n", why); return 1; }
        {
            id<MTLCommandBuffer> cb0 = [q commandBuffer];
            RSInput in0 = { t_sc0, nil, depth, nil, motion, t_made, nil, nil, nil };
            f.reset = true; f.frame = 1;
            if (rs_encode(net_sdr, cb0, &in0, &f, why, sizeof why) < 0) { fprintf(stderr, "seed A SDR: %s\n", why); return 1; }
            [cb0 commit]; [cb0 waitUntilCompleted];

            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            RSInput in1 = { t_sc1, t_sc0, depth, nil, motion, t_made, nil, nil, nil };
            f.reset = false; f.frame = 2;
            if (rs_encode(net_sdr, cb1, &in1, &f, why, sizeof why) != 1) { fprintf(stderr, "make A SDR: %s\n", why); return 1; }
            rs_hud_encode_output(&hud, cb1, hud.fence, RS_HUD_LAYER, t_made, t_hud1, t_sc1, t_cov, t_final, 0);
            [cb1 commit]; [cb1 waitUntilCompleted];
            [t_final getBytes:out_cpu.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            size_t checked = 0, diff = 0;
            for (size_t i = 0; i < size_t(W) * H; i++) {
                if (cover[i] == 255u) { checked++; if (out_cpu[i] != hud1[i]) diff++; }
            }
            if (!checked || diff) { fprintf(stderr, "FAIL case A SDR: checked=%zu diff=%zu\n", checked, diff); return 1; }
            printf("PASS case A SDR (layer): %zu opaque HUD px checked, 0 byte diff\n", checked);

            id<MTLCommandBuffer> plane_cb = [q commandBuffer];
            rs_hud_encode_output(&hud, plane_cb, hud.fence, RS_HUD_PLANE, t_sc1, nil, nil, nil, t_final, 0);
            [plane_cb commit]; [plane_cb waitUntilCompleted];
            [t_final getBytes:out_cpu.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            if (plane_cb.status != MTLCommandBufferStatusCompleted || out_cpu != scene1 || hud.tiles) {
                fprintf(stderr, "FAIL case E SDR: separate plane must preserve the scene without a HUD mask\n");
                return 1;
            }
            printf("PASS case E SDR (separate plane, 0 byte diff)\n");
        }

        // ---- Case A (HDR10 RGB10A2Unorm -> RGBA16Float Redstone -> RGB10A2Unorm) ----
        RSNet *net_f16 = rs_open(dev, folder, MTLPixelFormatRGBA16Float, { W, H, RW, RH }, nullptr, why, sizeof why);
        if (!net_f16) { fprintf(stderr, "redstone-hud: rs_open RGBA16Float failed: %s\n", why); return 1; }
        {
            std::vector<uint32_t> hsc0, hhd0, hsc1, hhd1, hout(W * H);
            std::vector<uint8_t> hcov;
            fill_scene_and_hud(hsc0, hhd0, hcov, 0, true);
            fill_scene_and_hud(hsc1, hhd1, hcov, 1, true);
            id<MTLTexture> th_sc0 = make_tex(dev, MTLPixelFormatRGB10A2Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> th_sc1 = make_tex(dev, MTLPixelFormatRGB10A2Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> th_hud1 = make_tex(dev, MTLPixelFormatRGB10A2Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> th_fin = make_tex(dev, MTLPixelFormatRGB10A2Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> tw0 = make_tex(dev, MTLPixelFormatRGBA16Float, W, H, rw, MTLStorageModePrivate);
            id<MTLTexture> tw1 = make_tex(dev, MTLPixelFormatRGBA16Float, W, H, rw, MTLStorageModePrivate);
            id<MTLTexture> twm = make_tex(dev, MTLPixelFormatRGBA16Float, W, H, rw, MTLStorageModePrivate);
            [th_sc0 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hsc0.data() bytesPerRow:W * 4];
            [th_sc1 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hsc1.data() bytesPerRow:W * 4];
            [th_hud1 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hhd1.data() bytesPerRow:W * 4];

            id<MTLCommandBuffer> cb0 = [q commandBuffer];
            rs_hud_encode_copy(&hud, cb0, hud.fence, th_sc0, tw0);
            RSInput in0 = { tw0, nil, depth, nil, motion, twm, nil, hud.fence, nil };
            f.reset = true; f.frame = 1;
            if (rs_encode(net_f16, cb0, &in0, &f, why, sizeof why) < 0) { fprintf(stderr, "seed A HDR10: %s\n", why); return 1; }
            [cb0 commit]; [cb0 waitUntilCompleted];

            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            rs_hud_encode_copy(&hud, cb1, hud.fence, th_sc1, tw1);
            RSInput in1 = { tw1, tw0, depth, nil, motion, twm, nil, hud.fence, nil };
            f.reset = false; f.frame = 2;
            if (rs_encode(net_f16, cb1, &in1, &f, why, sizeof why) != 1) { fprintf(stderr, "make A HDR10: %s\n", why); return 1; }
            rs_hud_encode_put_layer(&hud, cb1, hud.fence, twm, th_hud1, th_sc1, t_cov, th_fin, 1);
            [cb1 commit]; [cb1 waitUntilCompleted];
            [th_fin getBytes:hout.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            size_t checked = 0, diff = 0;
            for (size_t i = 0; i < size_t(W) * H; i++) {
                if (hcov[i] == 255u) { checked++; if (hout[i] != hhd1[i]) diff++; }
            }
            if (!checked || diff) { fprintf(stderr, "FAIL case A HDR10: checked=%zu diff=%zu\n", checked, diff); return 1; }
            printf("PASS case A HDR10 (layer): %zu opaque HUD px checked, 0 byte diff\n", checked);

            // ---- Case D (HDR10 layer over=0 preserves final-pass delta real_hud - scene_cur) ----
            std::vector<uint32_t> hgraded(W * H);
            for (size_t i = 0; i < size_t(W) * H; i++) {
                uint32_t v = hsc1[i];
                uint32_t r = (v & 0x3ffu) > 60u ? ((v & 0x3ffu) - 60u) : 0u;
                uint32_t g = ((v >> 10) & 0x3ffu) > 60u ? (((v >> 10) & 0x3ffu) - 60u) : 0u;
                uint32_t b = ((v >> 20) & 0x3ffu) > 60u ? (((v >> 20) & 0x3ffu) - 60u) : 0u;
                hgraded[i] = r | (g << 10) | (b << 20) | (3u << 30);
            }
            std::vector<uint8_t> cov0(W * H, 0u);
            id<MTLTexture> th_graded = make_tex(dev, MTLPixelFormatRGB10A2Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> t_cov0 = make_tex(dev, MTLPixelFormatR8Unorm, W, H, rw, MTLStorageModeShared);
            [th_graded replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:hgraded.data() bytesPerRow:W * 4];
            [t_cov0 replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:cov0.data() bytesPerRow:W];
            id<MTLCommandBuffer> cbd = [q commandBuffer];
            // Copy th_sc1 -> twm so made == scene_cur everywhere; with over=0, output must preserve th_graded.
            rs_hud_encode_copy(&hud, cbd, hud.fence, th_sc1, twm);
            rs_hud_encode_put_layer(&hud, cbd, hud.fence, twm, th_graded, th_sc1, t_cov0, th_fin, 1);
            [cbd commit]; [cbd waitUntilCompleted];
            [th_fin getBytes:hout.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            size_t bad_d = 0;
            for (size_t i = 0; i < size_t(W) * H; i++) {
                uint32_t a = hout[i], b = hgraded[i];
                int dr = abs(int(a & 0x3ffu) - int(b & 0x3ffu));
                int dg = abs(int((a >> 10) & 0x3ffu) - int((b >> 10) & 0x3ffu));
                int db = abs(int((a >> 20) & 0x3ffu) - int((b >> 20) & 0x3ffu));
                if (dr > 1 || dg > 1 || db > 1) bad_d++;
            }
            if (bad_d) { fprintf(stderr, "FAIL case D HDR10 (over=0 final-pass delta): %zu px diverged\n", bad_d); return 1; }
            printf("PASS case D HDR10 (layer over=0 preserves final-pass delta, 0 px > 1 LSB)\n");

            id<MTLCommandBuffer> plane_cb = [q commandBuffer];
            rs_hud_encode_output(&hud, plane_cb, hud.fence, RS_HUD_PLANE, twm, nil, nil, nil, th_fin, 1);
            [plane_cb commit]; [plane_cb waitUntilCompleted];
            [th_fin getBytes:hout.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            if (plane_cb.status != MTLCommandBufferStatusCompleted || hout != hsc1 || hud.tiles) {
                fprintf(stderr, "FAIL case E HDR10: separate plane must convert the scene without a HUD mask\n");
                return 1;
            }
            printf("PASS case E HDR10 (separate plane, 0 byte diff)\n");
        }
        rs_close(net_f16);

        // ---- Case C (learning fallback) & Case B (learnt HUD) ----
        {
            std::vector<uint32_t> s_cur, h_prev, h_cur, h_out(W * H);
            std::vector<uint8_t> cv;
            fill_scene_and_hud(s_cur, h_prev, cv, 0, false);
            id<MTLTexture> tp = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
            id<MTLTexture> tc = make_tex(dev, MTLPixelFormatRGBA8Unorm, W, H, rw, MTLStorageModeShared);
            [tp replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:h_prev.data() bytesPerRow:W * 4];
            int case_c_checked = 0;
            bool case_b_done = false;
            for (int fr = 1; fr <= 12; fr++) {
                fill_scene_and_hud(s_cur, h_cur, cv, fr, false);
                [tc replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:h_cur.data() bytesPerRow:W * 4];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                int ready = rs_hud_encode_learn(&hud, cb, hud.fence, tc, tp, motion, 0);
                if (!ready) {
                    // Case C: copy real picture unchanged.
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl waitForFence:hud.fence];
                    [bl copyFromTexture:tc toTexture:t_final];
                    [bl updateFence:hud.fence];
                    [bl endEncoding];
                    [cb commit]; [cb waitUntilCompleted];
                    if (fr == 1) {
                        [t_final getBytes:h_out.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
                        if (memcmp(h_out.data(), h_cur.data(), size_t(W) * H * 4) != 0) {
                            fprintf(stderr, "FAIL case C: real picture was modified\n"); return 1;
                        }
                        case_c_checked = 1;
                    }
                } else {
                    RSInput in = { tc, tp, depth, nil, motion, t_made, nil, hud.fence, nil };
                    f.reset = (fr == RS_HUD_READY_FRAMES);
                    f.frame = uint64_t(10 + fr);
                    int got = rs_encode(net_sdr, cb, &in, &f, why, sizeof why);
                    if (got < 0) { fprintf(stderr, "case B rs_encode: %s\n", why); return 1; }
                    if (got == 1) rs_hud_encode_output(&hud, cb, hud.fence, RS_HUD_LEARNT, t_made, tc, nil, nil, t_final, 0);
                    [cb commit]; [cb waitUntilCompleted];
                    if (got == 1 && !case_b_done) {
                        [t_final getBytes:h_out.data() bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
                        size_t checked = 0, diff = 0;
                        // Interior of the fixed map (well inside its learnt border).
                        for (unsigned y = 80; y < 240; y++) {
                            for (unsigned x = 80; x < 240; x++) {
                                size_t i = size_t(y) * W + x;
                                checked++;
                                if (h_out[i] != h_cur[i]) diff++;
                            }
                        }
                        if (!checked || diff) { fprintf(stderr, "FAIL case B SDR (learnt): checked=%zu diff=%zu\n", checked, diff); return 1; }
                        printf("PASS case B SDR (learnt): %zu opaque HUD px checked, 0 byte diff (frame %d)\n", checked, fr);
                        case_b_done = true;
                    }
                }
                std::swap(tp, tc);
                h_prev.swap(h_cur);
            }
            if (!case_c_checked) { fprintf(stderr, "FAIL case C not exercised\n"); return 1; }
            printf("PASS case C (learning fallback): 0 byte diff vs real frame\n");
            if (!rs_hud_mode_changed(&hud, RS_HUD_LEARNT, RS_HUD_PLANE) || hud.frames != 0 || !hud.fresh
                || rs_hud_mode_changed(&hud, RS_HUD_PLANE, RS_HUD_PLANE)
                || !rs_hud_mode_changed(&hud, RS_HUD_PLANE, RS_HUD_LEARNT)) {
                fprintf(stderr, "FAIL case E: HUD mode transitions must restart history and invalidate the old HUD mask\n");
                return 1;
            }
            printf("PASS case E (separate plane mode transitions)\n");
            if (!case_b_done) { fprintf(stderr, "FAIL case B did not complete\n"); return 1; }
        }
        rs_close(net_sdr);

        // ---- Timing comparison: m5, simd, simd32 (without HUD vs with HUD step) ----
        const char *ways[3] = { "m5", "simd", "simd32" };
        printf("\nTiming (1280x720 -> 1920x1080 RGBA8Unorm, 10 warmup + 30 timed):\n");
        for (int wi = 0; wi < 3; wi++) {
            RSNet *net = rs_open(dev, folder, MTLPixelFormatRGBA8Unorm, { W, H, RW, RH }, ways[wi], why, sizeof why);
            if (!net) { printf("  %-6s unavailable (%s)\n", ways[wi], why); continue; }
            double ms[2] = { 0, 0 };
            for (int with_hud = 0; with_hud < 2; with_hud++) {
                // Seed once
                id<MTLCommandBuffer> cb0 = [q commandBuffer];
                RSInput in0 = { t_sc0, nil, depth, nil, motion, t_made, nil, nil, nil };
                f.reset = true; f.frame = 1;
                rs_encode(net, cb0, &in0, &f, why, sizeof why);
                [cb0 commit]; [cb0 waitUntilCompleted];
                auto run_one = [&](int idx) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    RSInput in = { (idx & 1) ? t_sc1 : t_sc0, (idx & 1) ? t_sc0 : t_sc1, depth, nil, motion, t_made, nil, with_hud ? hud.fence : nil, nil };
                    f.reset = false; f.frame = uint64_t(idx + 2);
                    rs_encode(net, cb, &in, &f, why, sizeof why);
                    if (with_hud) rs_hud_encode_put_layer(&hud, cb, hud.fence, t_made, (idx & 1) ? t_hud1 : t_hud0, (idx & 1) ? t_sc1 : t_sc0, t_cov, t_final, 0);
                    [cb commit]; [cb waitUntilCompleted];
                    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                };
                for (int i = 0; i < 10; i++) run_one(i);
                double sum = 0;
                for (int i = 0; i < 30; i++) sum += run_one(10 + i);
                ms[with_hud] = sum / 30.0;
            }
            printf("  %-6s no_hud=%.3f ms  with_hud=%.3f ms  delta=+%.3f ms\n",
                   ways[wi], ms[0], ms[1], ms[1] - ms[0]);
            rs_close(net);
        }
        return 0;
    }
}
EOF

clang++ -arch arm64 -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=15.0 \
    -I"$root/bridge/metal" "$tmp/test.mm" -framework Foundation -framework Metal -o "$tmp/redstone-hud"
"$tmp/redstone-hud" "$folder"
