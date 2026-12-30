#!/bin/sh
# HAYT_METALFX_FG_SETTLE: on by default and off on request, and its shaders compile in every Metal version Wine may
# hand out (native ARM64 Wine gets an older one than Rosetta's). Then the step itself, as the bridge encodes it, on made-up
# pictures: a box that moves stands halfway and the HUD stays as it is. No Wine, no title files.
set -eu
cd "$(dirname "$0")/../.."
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
CLI_BIN="${CLI_BIN:-$PWD/target/debug/hayt}"
if [ ! -x "$CLI_BIN" ]; then
    CARGO_INCREMENTAL=0 cargo build -p hayt-cli >/dev/null
fi
for want in 1 0 swap; do
    if [ "$want" = 1 ]; then
        got=$(env -i PATH="$PATH" "$CLI_BIN" config --effective --profile seriesx-1440p-rt --host gpu=apple9,ram=64,macos=27,runtime=crossarch --format env | sed -n "s/^export HAYT_METALFX_FG_SETTLE='\\(.*\\)'\$/\\1/p")
    else
        got=$(env -i PATH="$PATH" HAYT_METALFX_FG_SETTLE="$want" "$CLI_BIN" config --effective --profile seriesx-1440p-rt --host gpu=apple9,ram=64,macos=27,runtime=crossarch --format env | sed -n "s/^export HAYT_METALFX_FG_SETTLE='\\(.*\\)'\$/\\1/p")
    fi
    [ "$got" = "$want" ] || { echo "HAYT_METALFX_FG_SETTLE is $got, not $want" >&2; exit 1; }
done
{
    printf '#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <math.h>\n#include "%s"\nstatic NSString *projection(void)\n{\n' "$PWD/bridge/metal/fg-settle-source.h"
    awk '/NSString \*code =/{on=1} on{print} on && /@"}\\n";$/{exit}' tools/metal/fg-projection/projected.h
    cat <<'TEST'
    return [code stringByAppendingString:FG_SETTLE_SOURCE];
}
// A car that stays still in both pictures above a fast road, and the road's motion landing on its lower part, as that of
// something that passes close by the camera does: the car must still be there between them.
static int still_car(id<MTLDevice> d, id<MTLLibrary> lib)
{
    enum { W = 512, H = 320, EDGE = 256, FAST = 80, N = W * H };
    static uint8_t pic[N * 4], back[N * 4]; static float z[N], mv[N * 2];
    struct { uint32_t w, h, ow, oh; float sx, sy; uint32_t reverse, flags; float f, invF, aspect, pad; } a = { W, H, W, H, 1, 1, 1, 1, 500, 1 / 500.f, 1, 0 };
    id<MTLBuffer> mid = [d newBufferWithLength:N * 4 options:0], camera = [d newBufferWithLength:16 options:0], field = [d newBufferWithLength:N * 8 options:0];
    id<MTLBuffer> scene = [d newBufferWithLength:256 + (W / 8) * (H / 8) * 16 options:0];
    float *light = (float *)scene.contents + 64; // behind the scene check
    for (int i = 0; i < (W / 8) * (H / 8) * 4; i++) light[i] = i % 4 == 3 ? 1.0f : 0.3f;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x, car = y < EDGE, from = y + FAST / 2;
        pic[i * 4] = car ? 200 : 70; pic[i * 4 + 1] = car ? 40 : 70; pic[i * 4 + 2] = car ? 30 : 70; pic[i * 4 + 3] = 255;
        z[i] = 0.5f; mv[i * 2 + 1] = car ? 0 : -FAST;
        ((uint32_t *)mid.contents)[i] = from >= EDGE && from < H ? 1000u << 22 | (uint32_t)(from * W + x) : 900u << 22 | (uint32_t)i;
    }
    id<MTLTexture> t[8];
    for (int i = 0; i < 8; i++) {
        BOOL depth = i == 0 || i == 6, motion = i == 1 || i == 7;
        MTLTextureDescriptor *q = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth ? MTLPixelFormatR32Float : motion ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        q.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        t[i] = [d newTextureWithDescriptor:q];
        [t[i] replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:depth ? (void *)z : motion ? (void *)mv : (void *)pic bytesPerRow:W * (motion ? 8 : 4)];
    }
    NSError *e = nil;
    id<MTLComputePipelineState> run = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wmSettle"] error:&e];
    if (!run) { fprintf(stderr, "wmSettle: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLBuffer> around = [d newBufferWithLength:N * 8 options:0];
    for (int i = 0; i < N; i++) { ((uint32_t *)around.contents)[i * 2] = ((uint32_t *)mid.contents)[i]; ((uint32_t *)around.contents)[i * 2 + 1] = ((uint32_t *)mid.contents)[i]; }
    id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    int32_t fl[4] = { W / 16, H / 16, 2, 0 };
    [ce setComputePipelineState:run];
    [ce setTextures:t withRange:NSMakeRange(0, 8)];
    [ce setTexture:t[4] atIndex:8];
    [ce setBuffer:around offset:0 atIndex:0]; [ce setBytes:&a length:sizeof a atIndex:1]; [ce setBuffer:camera offset:0 atIndex:2];
    [ce setBuffer:field offset:0 atIndex:3]; [ce setBuffer:scene offset:0 atIndex:4]; [ce setBytes:fl length:sizeof fl atIndex:5];
    [ce setBuffer:scene offset:0 atIndex:6];
    [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "wmSettle: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    [t[5] getBytes:back bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    int gone = 0;
    for (int y = 100; y < EDGE - 4; y++) for (int x = 40; x < W - 40; x++) gone += abs(back[(y * W + x) * 4] - 200) > 12;
    if (gone) fprintf(stderr, "the road shows through a car that stays still: %d pixels\n", gone);
    return gone != 0;
}
// One road in two pictures that darken towards their edges by a known amount: kernel dim must find out how much.
static int edges_dark(id<MTLDevice> d)
{
    enum { W = 1024, H = 640 };
    static uint8_t pic[2][W * H * 4]; static float mv[W * H * 2];
    const float A = -0.5f, B = -0.3f;
    for (int k = 0; k < 2; k++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float u = 2.0f * (x + 0.5f) / W - 1, w = 2.0f * (y + 0.5f) / H - 1, r = 0.5f * (u * u + w * w);
        int road = y + (k ? 90 : 0);
        float l = (150 + 25 * sinf(x * 0.05f) * cosf(road * 0.04f)) * expf(A * r + B * r * r);
        for (int c = 0; c < 4; c++) pic[k][(y * W + x) * 4 + c] = c == 3 ? 255 : (uint8_t)(l + 0.5f);
        mv[(y * W + x) * 2 + 1] = -90;
    }
    id<MTLTexture> t[3];
    for (int i = 0; i < 3; i++) {
        MTLTextureDescriptor *q = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i == 2 ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        t[i] = [d newTextureWithDescriptor:q];
        [t[i] replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:i == 2 ? (void *)mv : (void *)pic[i] bytesPerRow:W * (i == 2 ? 8 : 4)];
    }
    NSError *e = nil;
    id<MTLComputePipelineState> run = [d newComputePipelineStateWithFunction:[[d newLibraryWithSource:FG_FLOW_SOURCE options:nil error:nil] newFunctionWithName:@"dim"] error:&e];
    if (!run) { fprintf(stderr, "dim: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLBuffer> scene = [d newBufferWithLength:256 options:0];
    float one[2] = { 1, 1 };
    id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:run]; [ce setTextures:t withRange:NSMakeRange(0, 3)]; [ce setBuffer:scene offset:0 atIndex:0]; [ce setBytes:one length:8 atIndex:1];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "dim: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    const float *f = (const float *)scene.contents + 48;
    for (float r = 0; r <= 0.8f; r += 0.2f) {
        float off = f[0] * r + f[1] * r * r - (A * r + B * r * r);
        if (!(fabsf(off) < 0.03f)) { fprintf(stderr, "dim: %.3f %.3f, not %.3f %.3f\n", f[0], f[1], A, B); return 1; }
    }
    return 0;
}
// A dark vertical trunk (z=0.50, moving -18 px/frame) crossing a bright wall (z=0.02, moving -10 px/frame):
// pixels 2-6 px outside both left and right edges of the half-time trunk must stay bright wall (no dark silhouette fringe).
static int silhouette_halo(id<MTLDevice> d, id<MTLLibrary> lib, int sudden_start)
{
    enum { W = 640, H = 360, TRUNK_W = 24, OLD_X = 320, SHIFT = -18, WALL = -10, N = W * H };
    static uint8_t cur[N * 4], old[N * 4], out[N * 4];
    static float zCur[N], zOld[N], mvCur[N * 2], mvOld[N * 2];
    struct { uint32_t w, h, ow, oh; float sx, sy; uint32_t reverse, flags; float f, invF, aspect, pad; } a = { W, H, W, H, 1, 1, 1, 1, 500, 1 / 500.f, 1, 0 };
    id<MTLBuffer> mid = [d newBufferWithLength:N * 4 options:0], camera = [d newBufferWithLength:16 options:0], field = [d newBufferWithLength:N * 8 options:0];
    id<MTLBuffer> scene = [d newBufferWithLength:256 + (W / 8) * (H / 8) * 16 options:0];
    float *light = (float *)scene.contents + 64;
    for (int i = 0; i < (W / 8) * (H / 8) * 4; i++) light[i] = i % 4 == 3 ? 1.0f : 0.5f;
    const int curX = OLD_X + SHIFT, midX = OLD_X + SHIFT / 2;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        int inCur = x >= curX && x < curX + TRUNK_W && y >= 40 && y < H - 40;
        int inOld = x >= OLD_X && x < OLD_X + TRUNK_W && y >= 40 && y < H - 40;
        uint8_t cC = inCur ? 51 : 230, cO = inOld ? 51 : 230;
        cur[i * 4] = cur[i * 4 + 1] = cur[i * 4 + 2] = cC; cur[i * 4 + 3] = 255;
        old[i * 4] = old[i * 4 + 1] = old[i * 4 + 2] = cO; old[i * 4 + 3] = 255;
        zCur[i] = inCur ? 0.50f : 0.02f;
        zOld[i] = inOld ? 0.50f : 0.02f;
        mvCur[i * 2] = inCur ? -(float)SHIFT : -(float)WALL;
        mvOld[i * 2] = sudden_start ? 0.0f : (inOld ? -(float)SHIFT : -(float)WALL);
        mvCur[i * 2 + 1] = mvOld[i * 2 + 1] = 0.0f;
    }
    // Forward-splat mid at half-time (matching wmProject).
    uint32_t *m = (uint32_t *)mid.contents;
    memset(m, 0, N * 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = y * W + x;
        int tx = x + (int)lroundf(0.5f * mvCur[i * 2]);
        if (tx >= 0 && tx < W) {
            uint32_t rank = zCur[i] > 0.1f ? 900u : 100u;
            uint32_t key = (rank << 22) | (uint32_t)i;
            if (key > m[y * W + tx]) m[y * W + tx] = key;
        }
    }
    id<MTLBuffer> around = [d newBufferWithLength:N * 8 options:0];
    uint32_t *ar = (uint32_t *)around.contents;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        uint32_t key = m[y * W + x], thin = key;
        for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
            int qx = x + dx, qy = y + dy;
            if (qx < 0) qx = 0; if (qx >= W) qx = W - 1;
            if (qy < 0) qy = 0; if (qy >= H) qy = H - 1;
            if (m[qy * W + qx] > thin) thin = m[qy * W + qx];
        }
        ar[(y * W + x) * 2] = key;
        ar[(y * W + x) * 2 + 1] = thin;
    }
    id<MTLTexture> t[8];
    const void *src[8] = { zCur, mvCur, cur, old, cur, NULL, zOld, mvOld };
    for (int i = 0; i < 8; i++) {
        BOOL depth = i == 0 || i == 6, motion = i == 1 || i == 7;
        MTLTextureDescriptor *q = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth ? MTLPixelFormatR32Float : motion ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        q.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        t[i] = [d newTextureWithDescriptor:q];
        if (src[i]) [t[i] replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:src[i] bytesPerRow:W * (motion ? 8 : 4)];
    }
    NSError *e = nil;
    id<MTLComputePipelineState> run = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"wmSettle"] error:&e];
    if (!run) { fprintf(stderr, "wmSettle: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    int32_t fl[4] = { W / 16, H / 16, 2, 0 };
    [ce setComputePipelineState:run];
    [ce setTextures:t withRange:NSMakeRange(0, 8)];
    [ce setTexture:t[4] atIndex:8];
    [ce setBuffer:around offset:0 atIndex:0]; [ce setBytes:&a length:sizeof a atIndex:1]; [ce setBuffer:camera offset:0 atIndex:2];
    [ce setBuffer:field offset:0 atIndex:3]; [ce setBuffer:scene offset:0 atIndex:4]; [ce setBytes:fl length:sizeof fl atIndex:5];
    [ce setBuffer:scene offset:0 atIndex:6];
    [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "wmSettle: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    [t[5] getBytes:out bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    double sum = 0; int cnt = 0, maxDip = 0;
    for (int y = 80; y < H - 80; y++) {
        for (int dx = 2; dx <= 6; dx++) {
            int xs[2] = { midX - dx, midX + TRUNK_W - 1 + dx };
            for (int k = 0; k < 2; k++) {
                int v = out[(y * W + xs[k]) * 4];
                int dip = 230 - v;
                if (dip > maxDip) maxDip = dip;
                sum += fabs((double)dip) / 255.0;
                cnt++;
            }
        }
    }
    double meanErr = sum / cnt;
    printf("fg-settle: silhouette fringe check (%s): mean err %.4f, max dip %d/255\n",
           sudden_start ? "oldM=0" : "steady", meanErr, maxDip);
    if (meanErr >= 0.015 || maxDip >= 13) {
        fprintf(stderr, "dark silhouette fringe outside moving trunk (%s: mean %.4f, maxDip %d/255)\n",
                sudden_start ? "oldM=0" : "steady", meanErr, maxDip);
        return 1;
    }
    return 0;
}
int main(void)
{
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) { puts("fg-settle: no Metal device, shaders not compiled"); return 0; }
        static const MTLLanguageVersion versions[] = { MTLLanguageVersion2_3, MTLLanguageVersion2_4, MTLLanguageVersion3_0, MTLLanguageVersion3_1, MTLLanguageVersion3_2 };
        for (int i = 0; i < 5; i++) for (int k = 0; k < 2; k++) {
            MTLCompileOptions *o = [MTLCompileOptions new];
            o.languageVersion = versions[i];
            NSError *e = nil;
            if (![d newLibraryWithSource:k ? FG_FLOW_SOURCE : projection() options:o error:&e]) {
                fprintf(stderr, "Metal %lu.%lu, %s: %s\n", (unsigned long)versions[i] >> 16, (unsigned long)versions[i] & 0xffff, k ? "flow" : "settle", e.localizedDescription.UTF8String);
                return 1;
            }
        }
        if (edges_dark(d)) return 1;
        id<MTLLibrary> lib = [d newLibraryWithSource:projection() options:nil error:nil];
        if (still_car(d, lib)) return 1;
        if (silhouette_halo(d, lib, 0)) return 1;
        if (silhouette_halo(d, lib, 1)) return 1;
    }
    return 0;
}
TEST
} > "$root/t.m"
clang -Wall -Wno-unused-function -fobjc-arc -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$root/t.m" -o "$root/t"
"$root/t"
# The step's encoder cut out of the bridge, with stand-ins for what it takes from there.
mkdir "$root/x"
sed -n '/^static BOOL fg_project_encode_mtl4(/,/^}/p' bridge/metal/mtl4-fx.h > "$root/x/encode.h"
cat > "$root/step.m" <<'STEP'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdatomic.h>
#include <time.h>
typedef uint64_t u64;
static id<MTLDevice> device;
static id<MTLResidencySet> residency;
static id<MTLFence> mtl4_fence, mtl4_rfence;
static int mtl4_rfence_armed, mtl4_need_queue_bar, mtl4_last_was_render;
static _Atomic int mtl4_post_fault_bar;
static BOOL fg_project_enabled = YES;
static id<MTLTexture> fg_scene_cover;
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void make_resident(id<MTLAllocation> a) { [residency addAllocation:a]; [residency commit]; }
static void defer_unresident(id<MTLAllocation> a) { (void)a; }
static void residency_commit_dirty(void *q) { (void)q; }
static uint64_t mtl4_pres_push(id<MTLBuffer> b, size_t *used, const void *p, size_t n, NSMutableArray *r, NSMutableArray **u)
{
    (void)r; (void)u;
    size_t at = (*used + 255) & ~(size_t)255;
    memcpy((char *)b.contents + at, p, n);
    *used = at + n;
    return b.gpuAddress + at;
}
#include "tools/metal/fg-projection/projected.h"
#include "bridge/metal/fg-settle.h"
#include "bridge/metal/fg-car.h"
static BOOL fg_shadow_checks(void) { return NO; }
static void mtl4_fg_project_sync_residency(void)
{
    static id last;
    if (last == fg_project_map) return;
    last = fg_project_map;
    make_resident(fg_project_map); make_resident(fg_project_camera); make_resident(fg_project_depth); make_resident(fg_project_motion);
}
#include "encode.h"

enum { W = 640, H = 360, OW = 1280, OH = 720, BOX_W = 260, BOX_H = 200, BOX_Y = 240, STEP = 48 };
static float grain(int x, int y) { return 0.2f + 0.3f * (float)(((unsigned)(x >> 2) * 7349u ^ (unsigned)(y >> 2) * 9151u) % 97u) / 96.0f; }
// What is behind the box: how far it moves in a frame (the camera turns), and how strong its pattern is.
static const struct { int pan; float rough; } SCENES[] = { { 0, 1.0f }, { 0, 0.15f }, { 16, 1.0f } };
// 3: a car that keeps its place in the picture while the road runs out from under it (FALL pixels a frame), and its shadow
// on the road, which stays with it though the road's pixels carry the road's motion.
enum { CAR = 3, FALL = 70, SHADOW = 60, SOFT = 24 };
static int scene;
static float shade(int x, int y, int box)
{
    if (x < box || x >= box + BOX_W || y < BOX_Y + BOX_H) return 1.0f;
    return 0.25f + 0.75f * fminf(fmaxf((float)(y - BOX_Y - BOX_H - SHADOW) / SOFT, 0.0f), 1.0f);
}
// The colour at (x, y) with the box's left edge at `box`, what is behind it moved on by `back`; the box carries a pattern of its
// own along.
static float colour(int x, int y, int box, int back)
{
    if (x >= box && x < box + BOX_W && y >= BOX_Y && y < BOX_Y + BOX_H) return 0.45f + grain(x - box, y - BOX_Y);
    if (scene == CAR) return (0.5f + 0.1f * (grain(x, y + 512 - back) - 0.35f)) * shade(x, y, box);
    return 0.35f + SCENES[scene].rough * (grain(x + 512 - back, y) - 0.35f);
}
static uint32_t pixel(float c)
{
    uint32_t v = (uint32_t)(fminf(c, 1.0f) * 255.0f);
    return v | v << 8 | v << 16 | 255u << 24;
}
static float value(uint32_t p) { return (float)(p & 255u) / 255.0f; }
static int hud(int x, int y) { return x < 200 && y > OH - 100; }
static id<MTLTexture> picture(MTLPixelFormat f, NSUInteger w, NSUInteger h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    make_resident(t);
    return t;
}
static double off(const uint32_t *made, int x0, int x1, int box, int back)
{
    double sum = 0;
    int n = 0;
    for (int y = BOX_Y + 20; y < BOX_Y + BOX_H - 20; y++) for (int x = x0; x < x1; x++, n++) sum += fabs(value(made[y * OW + x]) - colour(x, y, box, back));
    return sum / n;
}
static void go(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> cb, dispatch_semaphore_t done)
{
    __block NSError *bad = nil;
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { bad = fb.error; dispatch_semaphore_signal(done); }];
    [q commit:&cb count:1 options:o];
    assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
    if (bad) { fprintf(stderr, "%s\n", bad.localizedDescription.UTF8String); exit(1); }
}
// What the last step made of the two pictures as a whole: over 0.22 it is a cut.
static float cut_seen(id<MTL4CommandQueue> q, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb, dispatch_semaphore_t done)
{
    id<MTLBuffer> b = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    make_resident(b);
    [al reset];
    [cb beginCommandBufferWithAllocator:al];
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce copyFromBuffer:fg_flow_scene sourceOffset:0 toBuffer:b destinationOffset:0 size:256];
    [ce endEncoding];
    [cb endCommandBuffer];
    go(q, cb, done);
    return *(const float *)b.contents;
}
// HAYT_METALFX_FG_FACTOR=3: two pictures a call, at one and two thirds, by the bridge's own encoder.
typedef struct { __unsafe_unretained id<MTLTexture> cur, prev, ui, depth, motion; BOOL reset, layered; } Pair;
static void pair(id<MTL4CommandQueue> q, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at, id<MTLBuffer> numbers,
                 dispatch_semaphore_t done, Pair p, id<MTLTexture> first, id<MTLTexture> second)
{
    [al reset];
    [cb beginCommandBufferWithAllocator:al];
    size_t used = 0;
    BOOL ok = fg_project_encode_mtl4(cb, at, numbers, &used, p.cur, p.prev, p.ui, first, p.depth, p.motion, 1.0f, 1.0f, 60.0f, YES, p.reset, [NSMutableArray new], 0, YES, NO, p.layered, second);
    assert(ok);
    [cb endCommandBuffer];
    go(q, cb, done);
}
static void dressed(uint32_t *px) { for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) if (hud(x, y)) px[y * OW + x] = pixel(0.9f); }
static void thirds(id<MTL4CommandQueue> q, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at, id<MTLBuffer> numbers,
                   dispatch_semaphore_t done, id<MTLTexture> const pic[3], id<MTLTexture> const depth[3], id<MTLTexture> const motion[3], id<MTLTexture> ui, int was)
{
    const NSUInteger row = OW * 4;
    const MTLRegion all = MTLRegionMake2D(0, 0, OW, OH), drawn = MTLRegionMake2D(0, 0, W, H);
    id<MTLTexture> out[2] = { picture(ui.pixelFormat, OW, OH), picture(ui.pixelFormat, OW, OH) }, twin = picture(ui.pixelFormat, OW, OH), bare = picture(ui.pixelFormat, OW, OH);
    uint32_t *px = malloc(row * OH), *want = malloc(row * OH);
    float *m = malloc(W * H * 8);
#define READ(T, TO) [(T) getBytes:(TO) bytesPerRow:row fromRegion:all mipmapLevel:0]
#define HUD(T) (READ(T, want), dressed(want), [bare replaceRegion:all mipmapLevel:0 withBytes:want bytesPerRow:row])
#define BOX(LEFT) off(px, (LEFT) + 12, (LEFT) + BOX_W - 12, (LEFT), 0)
    // Forward, without and with a history before it: the box a third and two thirds of the way, the HUD in its place.
    for (int part = 0; part < 2; part++) {
        HUD(pic[part + 1]);
        pair(q, al, cb, at, numbers, done, (Pair){ pic[part + 1], pic[part], bare, depth[part + 1], motion[part + 1], !part, NO }, out[0], out[1]);
        for (int i = 0; i < 2; i++) {
            READ(out[i], px);
            const int left = was + (part - 1) * STEP + (i + 1) * STEP / 3;
            const double here = BOX(left), other = BOX(left + (i ? -1 : 1) * STEP / 3);
            printf("fg-settle: %d/3%s: off by %.4f in the box, %.4f if it were the other third\n", i + 1, part ? "" : " without a history", here, other);
            assert(here < 0.01 && other > 0.05);
            for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) if (hud(x, y)) assert(px[y * OW + x] == pixel(0.9f));
        }
    }
    // Backward: what was at one third is at two thirds.
    id<MTLTexture> back = picture(MTLPixelFormatRG32Float, W, H);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const int in = 2 * x >= was && 2 * x < was + BOX_W && 2 * y >= BOX_Y && 2 * y < BOX_Y + BOX_H;
        m[2 * (y * W + x)] = in ? STEP / 2.0f : 0.0f; m[2 * (y * W + x) + 1] = 0;
    }
    [back replaceRegion:drawn mipmapLevel:0 withBytes:m bytesPerRow:W * 8];
    HUD(pic[1]);
    pair(q, al, cb, at, numbers, done, (Pair){ pic[1], pic[2], bare, depth[1], back, YES, NO }, out[0], out[1]);
    for (int i = 0; i < 2; i++) { READ(out[i], px); const double e = BOX(was + (2 - i) * STEP / 3); assert(e < 0.01); }
    // Two pictures alike and motion that is no number, or off the screen: the same picture, untouched.
    READ(pic[1], want);
    [twin replaceRegion:all mipmapLevel:0 withBytes:want bytesPerRow:row];
    [bare replaceRegion:all mipmapLevel:0 withBytes:want bytesPerRow:row];
    const float bad[] = { NAN, INFINITY, -1e30f, 0 };
    for (int k = 0; k < 4; k++) {
        for (int i = 0; i < W * H * 2; i++) m[i] = bad[k];
        [back replaceRegion:drawn mipmapLevel:0 withBytes:m bytesPerRow:W * 8];
        pair(q, al, cb, at, numbers, done, (Pair){ pic[1], twin, bare, depth[1], back, !k, NO }, out[0], out[1]);
        for (int i = 0; i < 2; i++) { READ(out[i], px); assert(!memcmp(px, want, row * OH)); }
    }
    // A hard cut: both are the new picture.
    for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) want[y * OW + x] = pixel(0.45f + 1.2f * grain(x + y / 3, y + 40));
    [twin replaceRegion:all mipmapLevel:0 withBytes:want bytesPerRow:row];
    [bare replaceRegion:all mipmapLevel:0 withBytes:want bytesPerRow:row];
    pair(q, al, cb, at, numbers, done, (Pair){ twin, pic[2], bare, depth[0], motion[0], NO, NO }, out[0], out[1]);
    for (int i = 0; i < 2; i++) { READ(out[i], px); assert(!memcmp(px, want, row * OH)); }
    // Nothing is kept: 200 calls more leave the GPU's memory as it was.
    const NSUInteger held = device.currentAllocatedSize;
    for (int k = 0; k < 200; k++) @autoreleasepool { pair(q, al, cb, at, numbers, done, (Pair){ pic[1 + (k & 1)], pic[2 - (k & 1)], ui, depth[1], motion[1], NO, NO }, out[0], out[1]); }
    printf("fg-settle: 200 pairs: %lld KiB more\n", ((long long)device.currentAllocatedSize - (long long)held) / 1024);
    assert(device.currentAllocatedSize <= held + (1 << 20));
#undef READ
#undef BOX
#undef HUD
    free(px); free(want); free(m);
}
// fg-car.h on made-up pictures: a car ahead turns in the picture above a world that stands still. The turn and shift it
// finds must lead each place of the car where its motion does, and a second run on a car at rest must find nothing to do.
static void car_turns(id<MTL4CommandQueue> q, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb, id<MTL4ArgumentTable> at, id<MTLBuffer> numbers,
                      dispatch_semaphore_t done)
{
    enum { X0 = 224, X1 = 416, Y0 = 162, Y1 = 288 };
    const MTLRegion drawn = MTLRegionMake2D(0, 0, W, H), all = MTLRegionMake2D(0, 0, OW, OH);
    id<MTLTexture> depth = picture(MTLPixelFormatR32Float, W, H), motion = picture(MTLPixelFormatRG32Float, W, H), shown = picture(MTLPixelFormatRGBA8Unorm, OW, OH);
    float *z = malloc(W * H * 4), *m = malloc(W * H * 8);
    uint32_t *px = malloc(OW * OH * 4);
    for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) px[y * OW + x] = pixel(grain(x, y));
    [shown replaceRegion:all mipmapLevel:0 withBytes:px bytesPerRow:OW * 4];
    id<MTLBuffer> back = [device newBufferWithLength:FG_CAR_FOUND options:MTLResourceStorageModeShared];
    make_resident(back);
    assert(fg_car_ready(device, W, H));
    for (int turning = 1; turning >= 0; turning--) {
        const float angle = turning ? 0.08f : 0.0f, cx = W / 2, cy = (Y0 + Y1) / 2, co = cosf(angle), si = sinf(angle);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const int i = y * W + x, car = x >= X0 && x < X1 && y >= Y0 && y < Y1;
            const float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
            z[i] = car ? 1.0f / 16 : 1.0f / (64 + 4 * (x % 16) + (H - y));
            m[2 * i] = car ? co * dx - si * dy - dx : 0;
            m[2 * i + 1] = car ? si * dx + co * dy - dy : 0;
        }
        [depth replaceRegion:drawn mipmapLevel:0 withBytes:z bytesPerRow:W * 4];
        [motion replaceRegion:drawn mipmapLevel:0 withBytes:m bytesPerRow:W * 8];
        const FGCarParams p = { W, H, 1, 1, 1, 0, 0.5f, 1.15f };
        [al reset];
        [cb beginCommandBufferWithAllocator:al];
        size_t used = 0;
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce fillBuffer:fg_car_found range:NSMakeRange(0, FG_CAR_FOUND) value:0];
        [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        [ce setArgumentTable:at];
        fg_car_encode(ce, at, mtl4_pres_push(numbers, &used, &p, sizeof p, nil, NULL), depth, motion, depth, motion, shown, shown);
        [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [ce copyFromBuffer:fg_car_found sourceOffset:0 toBuffer:back destinationOffset:0 size:FG_CAR_FOUND];
        [ce endEncoding];
        [cb endCommandBuffer];
        go(q, cb, done);
        const float (*found)[4] = back.contents;
        double worst = 0;
        for (int y = Y0 + 8; turning && y < Y1; y += 24) for (int x = X0 + 8; x < X1; x += 24) {
            const float far = 16, h[4] = { (x + 0.5f - 0.5f * W) / H * far, (y + 0.5f - 0.5f * H) / H * far, far, 1 };
            float was[3] = { 0, 0, 0 };
            for (int r = 0; r < 3; r++) for (int k = 0; k < 4; k++) was[r] += found[20 + r][k] * h[k];
            const double ex = was[0] / was[2] * H + 0.5 * W - (x + 0.5) - m[2 * (y * W + x)], ey = was[1] / was[2] * H + 0.5 * H - (y + 0.5) - m[2 * (y * W + x) + 1];
            worst = fmax(worst, sqrt(ex * ex + ey * ey));
        }
        printf("fg-settle: car %s: holds %.0f, on foot %.0f, a jump %.0f, off by %.2f drawn pixels at worst\n", turning ? "turning" : "at rest",
               found[29][0], found[29][1], found[32][0], worst);
        assert(found[32][0] == 0);
        if (turning) assert(found[29][0] > 0 && found[29][1] != 2 && worst < 1.0);
        else assert(found[29][0] == 0 || found[29][1] == 2);
    }
    free(z); free(m); free(px);
}
int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        // The car passes (fg-car.h) compile on any Metal 3 GPU, so they are checked where the step itself cannot run.
        if (device) assert(fg_car_compile(device));
        if (!device || ![device supportsFamily:MTLGPUFamilyMetal4]) { puts("fg-settle: no Metal 4, the step not run"); return 0; }
        residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        mtl4_fence = [device newFence]; mtl4_rfence = [device newFence];
        id<MTL4CommandQueue> q = [device newMTL4CommandQueue];
        [q addResidencySet:residency];
        id<MTL4CommandAllocator> al = [device newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device newCommandBuffer];
        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 8; ad.maxTextureBindCount = 9; // the bridge's own table
        id<MTL4ArgumentTable> at = [device newArgumentTableWithDescriptor:ad error:nil];
        id<MTLBuffer> numbers = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        make_resident(numbers);
        assert(fg_project_compile(device));
        assert(fg_settle_pso);
        const char *which = getenv("SCENE");
        scene = which ? atoi(which) : 0;
        MTLPixelFormat f = MTLPixelFormatRGBA8Unorm;
        id<MTLTexture> pic[3] = { picture(f, OW, OH), picture(f, OW, OH), picture(f, OW, OH) }, ui = picture(f, OW, OH), made = picture(f, OW, OH);
        id<MTLTexture> depth[3], motion[3];
        for (int n = 0; n < 3; n++) { depth[n] = picture(MTLPixelFormatR32Float, W, H); motion[n] = picture(MTLPixelFormatRG32Float, W, H); }
        uint32_t *px = malloc(OW * OH * 4);
        float *z = malloc(W * H * 4), *m = calloc(W * H, 8);
        const int step = scene == CAR ? 0 : STEP, was = 400, is = was + step, pan = scene == CAR ? FALL : SCENES[scene].pan; // in the last two pictures of three: the step looks at the motion before as well
        for (int n = 0; n < 3; n++) {
            int here = was + (n - 1) * step;
            for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) px[y * OW + x] = pixel(colour(x, y, here, n * pan));
            [pic[n] replaceRegion:MTLRegionMake2D(0, 0, OW, OH) mipmapLevel:0 withBytes:px bytesPerRow:OW * 4];
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int in = 2 * x >= here && 2 * x < here + BOX_W && 2 * y >= BOX_Y && 2 * y < BOX_Y + BOX_H;
                z[y * W + x] = in ? 0.5f : 0.01f;
                m[2 * (y * W + x)] = scene == CAR ? 0.0f : (in ? -STEP : -pan) / 2.0f; // in drawn pixels, to where it was
                m[2 * (y * W + x) + 1] = scene == CAR && !in ? -FALL / 2.0f : 0.0f;
            }
            [depth[n] replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:z bytesPerRow:W * 4];
            [motion[n] replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:m bytesPerRow:W * 8];
        }
        for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) if (hud(x, y)) px[y * OW + x] = pixel(0.9f);
        [ui replaceRegion:MTLRegionMake2D(0, 0, OW, OH) mipmapLevel:0 withBytes:px bytesPerRow:OW * 4];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        id<MTLBuffer> map = [device newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> near = [device newBufferWithLength:W * H * 8 options:MTLResourceStorageModeShared];
        make_resident(map); make_resident(near);
        for (int part = 0; part < 3; part++) {
            [al reset];
            [cb beginCommandBufferWithAllocator:al];
            size_t used = 0;
            if (part < 2) {
                assert(fg_project_encode_mtl4(cb, at, numbers, &used, pic[part + 1], pic[part], ui, made, depth[part + 1], motion[part + 1], 1.0f, 1.0f,
                                              60.0f, YES, !part, [NSMutableArray new], 0, YES, NO, NO, nil));
            } else {
                id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce copyFromBuffer:fg_project_map sourceOffset:0 toBuffer:map destinationOffset:0 size:W * H * 4];
                [ce copyFromBuffer:fg_flow_around sourceOffset:0 toBuffer:near destinationOffset:0 size:W * H * 8];
                [ce endEncoding];
            }
            [cb endCommandBuffer];
            go(q, cb, done);
        }
        [made getBytes:px bytesPerRow:OW * 4 fromRegion:MTLRegionMake2D(0, 0, OW, OH) mipmapLevel:0];
        const int mid = was + step / 2;
        const int half = pan + pan / 2;
        if (scene == CAR) {
            // Right under the car, where the road came out half a frame ago, and below, to the end of the shadow.
            double under = 0, below = 0;
            for (int y = 4; y < FALL + SHADOW; y++) for (int x = was + 20; x < was + BOX_W - 20; x++) {
                double e = fabs(value(px[(BOX_Y + BOX_H + y) * OW + x]) - colour(x, BOX_Y + BOX_H + y, was, half)) / (BOX_W - 40);
                if (y < FALL / 2) under += e / (FALL / 2 - 4); else below += e / (FALL / 2 + SHADOW);
            }
            printf("fg-settle: a car's shadow, flow 1/%lu: off by %.4f where the road comes out, %.4f below\n", (unsigned long)fg_flow_div(), under, below);
            assert(under < 0.02 && below < 0.02);
            return 0;
        }
        double box = off(px, mid + 12, mid + BOX_W - 12, mid, half), behind = off(px, was, mid - 6, mid, half), ahead = off(px, mid + BOX_W + 6, is + BOX_W, mid, half);
        // What the same places would be off by in a picture that only repeats the one before or the one after.
        double stale = off(px, mid + 12, mid + BOX_W - 12, was, half), moved = off(px, mid + 12, mid + BOX_W - 12, is, half);
        printf("fg-settle: scene %d, flow 1/%lu: off by %.4f in the box halfway, %.4f where it left, %.4f where it comes (the box elsewhere: %.3f, %.3f)\n",
               scene, (unsigned long)fg_flow_div(), box, behind, ahead, stale, moved);
        // The strip it leaves is whole in the second picture, the one it comes to in the first.
        assert(box < 0.01 && stale > 0.05 && moved > 0.05 && behind < 0.01 && ahead < 0.01);
        for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) if (hud(x, y)) assert(px[y * OW + x] == pixel(0.9f));
        // What stands around each drawn pixel is what looking there one by one finds.
        const uint32_t *k = map.contents, (*got)[2] = near.contents;
        int box_cells = 0;
#define AT(X, Y) k[MIN(MAX(y + (Y), 0), H - 1) * W + MIN(MAX(x + (X), 0), W - 1)]
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            uint32_t key = AT(0, 0), thin = key;
            for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) thin = MAX(thin, AT(i, j));
            uint32_t fill = MAX(MAX(MIN(AT(-1, 0), AT(1, 0)), MIN(AT(0, -1), AT(0, 1))), MAX(MIN(AT(-1, -1), AT(1, 1)), MIN(AT(1, -1), AT(-1, 1))));
            fill = MAX(fill, MAX(MAX(MIN(AT(-1, 0), AT(2, 0)), MIN(AT(-2, 0), AT(1, 0))), MAX(MIN(AT(0, -1), AT(0, 2)), MIN(AT(0, -2), AT(0, 1)))));
            if (fill >> 22 > (key >> 22) + 2) key = fill;
            assert(got[y * W + x][0] == key && got[y * W + x][1] == thin);
            box_cells += key != AT(0, 0) || thin != key;
        }
        assert(box_cells > 100); // the picture has places where it matters
        if (scene == 0 && !fg_project_thirds()) car_turns(q, al, cb, at, numbers, done);
        if (fg_project_thirds()) { thirds(q, al, cb, at, numbers, done, pic, depth, motion, ui, was); return 0; }
        // A hard cut, to a brighter place: no mix of the two, the new picture as it is. Without one it was not taken for one.
        const float calm = cut_seen(q, al, cb, done);
        for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) px[y * OW + x] = pixel(0.45f + 1.2f * grain(x + y / 3, y + 40));
        for (int n = 0; n < 2; n++) [n ? ui : pic[0] replaceRegion:MTLRegionMake2D(0, 0, OW, OH) mipmapLevel:0 withBytes:px bytesPerRow:OW * 4];
        [al reset];
        [cb beginCommandBufferWithAllocator:al];
        size_t used = 0;
        assert(fg_project_encode_mtl4(cb, at, numbers, &used, pic[0], pic[2], ui, made, depth[0], motion[0], 1.0f, 1.0f, 60.0f, YES, NO, [NSMutableArray new], 0, YES, NO, NO, nil));
        [cb endCommandBuffer];
        go(q, cb, done);
        const float cut = cut_seen(q, al, cb, done);
        uint32_t *got_px = malloc(OW * OH * 4);
        [made getBytes:got_px bytesPerRow:OW * 4 fromRegion:MTLRegionMake2D(0, 0, OW, OH) mipmapLevel:0];
        printf("fg-settle: flow 1/%lu: %.3f for the box, %.3f for a hard cut (over 0.22 is one)\n", (unsigned long)fg_flow_div(), calm, cut);
        assert(calm < 0.22f && cut > 0.22f && !memcmp(got_px, px, OW * OH * 4));
    }
    return 0;
}
STEP
clang -Wall -Wno-unused-function -Wno-unused-variable -fobjc-arc -mmacosx-version-min=26.0 -I. -I"$root/x" -framework Foundation -framework Metal "$root/step.m" -o "$root/step"
for div in 2 4; do for scene in 0 1 2 3; do
    SCENE=$scene HAYT_METALFX_FG_SETTLE=1 HAYT_METALFX_FG_FLOW_DIV=$div "$root/step"
done
    HAYT_METALFX_FG_FACTOR=3 HAYT_METALFX_FG_SETTLE=1 HAYT_METALFX_FG_FLOW_DIV=$div "$root/step"
done
echo 'FG settle checks passed'
