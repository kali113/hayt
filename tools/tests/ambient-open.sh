#!/bin/sh
# HAYT_AMBIENT_OPEN (bridge/metal/ambient-source.h): the estimate's own passes, as the bridge runs them, over places built
# of boxes: a street, rooms, a tunnel, a hall, a car's roof, a camera held down, a quick look up, a walk indoors, night.
# A street is taken for open and its shade is lifted; what has a roof is not; the change comes over several pictures; at
# night and with the share at 0 nothing is different.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ambient-open.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include "ambient-source.h"
enum { W = 640, H = 360, RW = 320, RH = 180, CELLS = 2304, FLOOR_AT = 2 * CELLS + 1, SAYS_AT = FLOOR_AT + 1 + 288,
       OPEN_AT = SAYS_AT + 3 * 576, UP_AT = OPEN_AT + 1, ALL_CELLS = 2 * CELLS + 2 + 288 + 4 * 576 + 3 + 3 * 32, WORDS = 34 };
typedef struct { float lo[3], hi[3]; } Box;
typedef struct { const Box *box; int count; } Place;
typedef struct { float eye[3], yaw, pitch; } Camera;
#define PLACE(b) (Place){ b, (int)(sizeof b / sizeof *b) }
#define GROUND { { -500, -1, -500 }, { 500, 0, 500 } }

// Two rows of houses 12 m high, 12 m apart, along z.
static const Box STREET[] = { GROUND, { { -16, 0, -200 }, { -6, 12, 200 } }, { { 6, 0, -200 }, { 16, 12, 200 } } };
// The same with a house across it, 14 m ahead, whose front says how the camera is pitched.
static const Box CORNER[] = { GROUND, { { -16, 0, -200 }, { -6, 12, 200 } }, { { 6, 0, -200 }, { 16, 12, 200 } }, { { -6, 0, 14 }, { 6, 12, 24 } } };
// A room of 6 x 6 x 3 m.
static const Box ROOM[] = { GROUND, { { -3.3f, 0, -3.3f }, { -3, 3, 3.3f } }, { { 3, 0, -3.3f }, { 3.3f, 3, 3.3f } },
    { { -3.3f, 0, -3.3f }, { 3.3f, 3, -3 } }, { { -3.3f, 0, 3 }, { 3.3f, 3, 3.3f } }, { { -3.3f, 3, -3.3f }, { 3.3f, 3.3f, 3.3f } } };
// A tunnel 7 m wide and 4 m high, 80 m each way.
static const Box TUNNEL[] = { GROUND, { { -4.5f, 0, -80 }, { -3.5f, 4, 80 } }, { { 3.5f, 0, -80 }, { 4.5f, 4, 80 } },
    { { -4.5f, 4, -80 }, { 4.5f, 5, 80 } }, { { -4.5f, 0, 80 }, { 4.5f, 5, 81 } }, { { -4.5f, 0, -81 }, { 4.5f, 5, -80 } } };
// A hall of 24 x 30 x 8 m.
static const Box HALL[] = { GROUND, { { -13, 0, -15 }, { -12, 8, 15 } }, { { 12, 0, -15 }, { 13, 8, 15 } }, { { -13, 0, -16 }, { 13, 8, -15 } },
    { { -13, 0, 15 }, { 13, 8, 16 } }, { { -13, 8, -16 }, { 13, 9, 16 } } };
// The street seen from inside a car: its roof 30 cm over the eye, its bonnet below.
static const Box CAR[] = { GROUND, { { -16, 0, -200 }, { -6, 12, 200 } }, { { 6, 0, -200 }, { 16, 12, 200 } },
    { { -0.9f, 1.55f, -1.2f }, { 0.9f, 1.65f, 0.6f } }, { { -0.9f, 0.3f, 0.7f }, { 0.9f, 0.9f, 2.2f } } };

static float shot[H][W];
static void render(Place p, Camera c)
{
    const float tan_y = 0.45f, cp = cosf(c.pitch), sp = sinf(c.pitch), cy = cosf(c.yaw), sy = sinf(c.yaw);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float vx = ((x + 0.5f) / W * 2 - 1) * tan_y * W / H, vy = -((y + 0.5f) / H * 2 - 1) * tan_y;
        float fy = vy * cp + sp, fz = cp - vy * sp; // pitched, z forward; then turned
        float way[3] = { vx * cy + fz * sy, fy, fz * cy - vx * sy };
        float inv[3] = { 1 / way[0], 1 / way[1], 1 / way[2] }, best = 1e30f;
        for (int b = 0; b < p.count; b++) {
            float in = 0, out = best;
            for (int a = 0; a < 3; a++) {
                float t0 = (p.box[b].lo[a] - c.eye[a]) * inv[a], t1 = (p.box[b].hi[a] - c.eye[a]) * inv[a];
                in = fmaxf(in, fminf(t0, t1)); out = fminf(out, fmaxf(t0, t1));
            }
            if (in <= out && in > 0) best = in;
        }
        shot[y][x] = best < 900 ? 0.1f / best : 0; // reversed depth, as far as the view goes: t is the view's z
    }
}

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> kernels[8];
static id<MTLBuffer> cells, points;
static id<MTLTexture> depth, radiance, dome, light, reflection;

static id<MTLTexture> texture(int w, int h, MTLPixelFormat f)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; d.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:d];
}

static void constants(uint32_t *u, float share)
{
    float s[WORDS] = { 1, 1, 0.6f, 0.1f, 0.45f, 0.1f, 0, 0, 0, 0, 0, 0, 0, 0, 1.0f / 30, 0.5f, 0.2f, 1.2f, 0.2f, 2.5f,
        0.36f * 0.22f, 0.01f, 0.4f, 0, 0, 0, 0, 0, 0.15f, 0, share, 1, 1, 0 };
    memcpy(u, s, sizeof s);
}

// One picture: keep, mean, place, gather, raise, as the bridge dispatches them.
static void frame(float share, int cut)
{
    [depth replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:shot bytesPerRow:W * 4];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int pass = 0; pass < 5; pass++) {
        uint32_t u[WORDS]; constants(u, share);
        u[7] = pass == 0 ? RW : W; u[8] = pass == 0 ? RH : H;
        u[26] = pass < 2 ? 16 : RW; u[27] = pass < 2 ? 8 : RH; // the dome's size for the mean, the radiance's for the places
        if (cut && pass < 2) { float one = 1; memcpy(u + 33, &one, 4); }
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:kernels[pass]];
        [en setBuffer:cells offset:0 atIndex:0]; [en setBuffer:points offset:0 atIndex:1]; [en setBytes:u length:sizeof u atIndex:2];
        if (pass == 4) [en setTexture:light atIndex:0];
        [en setTexture:(pass == 0 ? radiance : depth) atIndex:1];
        if (pass == 1) [en setTexture:dome atIndex:2];
        if (pass == 2) [en setTexture:radiance atIndex:2];
        const MTLSize groups[5] = { {8, 9, 1}, {1, 1, 1}, {8, 9, 1}, {20, 45, 1}, {(W + 7) / 8, (H + 7) / 8, 1} };
        const MTLSize threads[5] = { {8, 4, 1}, {1, 1, 1}, {8, 4, 1}, {8, 2, 1}, {8, 8, 1} };
        [en dispatchThreadgroups:groups[pass] threadsPerThreadgroup:threads[pass]]; [en endEncoding];
    }
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); exit(1); }
}

static const float *cell(int at) { return (const float *)cells.contents + 4 * at; }
static float openness(void) { return cell(OPEN_AT)[0]; }
static float up_pitch(void) { return atan2f(cell(UP_AT)[2], cell(UP_AT)[1]); }

static void sky(float level)
{
    static __fp16 px[8][16][4];
    for (int y = 0; y < 8; y++) for (int x = 0; x < 16; x++) { for (int k = 0; k < 3; k++) px[y][x][k] = level; px[y][x][3] = 1; }
    [dome replaceRegion:MTLRegionMake2D(0, 0, 16, 8) mipmapLevel:0 withBytes:px bytesPerRow:16 * 8];
}

static void forget(void) { memset(cells.contents, 0, cells.length); memset(points.contents, 0, points.length); }

// Pictures of `place`, the eye turning to and fro by `sway` radians over two seconds, `count` of them; the largest step
// of the openness in one picture is added to `step`.
static void look(Place place, Camera c, float sway, int count, float *step)
{
    for (int f = 0; f < count; f++) {
        Camera now = c; now.yaw += sway * sinf(f * 6.2831853f / 60);
        float before = openness();
        render(place, now); frame(0.55f, 0);
        if (step) *step = fmaxf(*step, fabsf(openness() - before));
    }
}

static float unpack(uint32_t v) { return ((v >> 9) & 511) * exp2f((float)(v >> 27) - 24); }
// The mean light written over a patch of the picture, around (x, y) in parts of it.
static float lit(float x, float y)
{
    static uint32_t px[H][W];
    [light getBytes:px bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    double sum = 0;
    for (int b = -8; b < 8; b++) for (int a = -8; a < 8; a++) sum += unpack(px[(int)(y * H) + b][(int)(x * W) + a]);
    return sum / 256;
}

static int failed;
static void expect(int ok, const char *what, float got)
{
    printf("%s %-78s %.3f\n", ok ? "ok  " : "FAIL", what, got);
    failed += !ok;
}

// The picture just rendered, lit with the share and without it, from the same state.
static void both(float x, float y, float *with, float *without)
{
    NSData *c = [NSData dataWithBytes:cells.contents length:cells.length];
    frame(0, 0); *without = lit(x, y);
    memcpy(cells.contents, c.bytes, c.length);
    frame(0.55f, 0); *with = lit(x, y);
}

int main(void) { @autoreleasepool {
    device = MTLCreateSystemDefaultDevice();
    if (!device) { puts("ambient-open: no Metal device; skipping"); return 0; }
    MTLCompileOptions *co = [MTLCompileOptions new]; co.mathMode = MTLMathModeSafe;
    co.preprocessorMacros = @{ @"AMBIENT_SHADE": @1, @"AMBIENT_RECIP": @1, @"AMBIENT_UNROLL": @1 };
    NSError *e = nil;
    id<MTLLibrary> l = [device newLibraryWithSource:@(AMBIENT_SOURCE) options:co error:&e];
    if (!l) { NSLog(@"%@", e); return 1; }
    NSArray *names = @[ @"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold", @"ambient_hold_f" ];
    for (int i = 0; i < 8; i++) {
        kernels[i] = [device newComputePipelineStateWithFunction:[l newFunctionWithName:names[i]] error:&e];
        if (!kernels[i]) { NSLog(@"%@: %@", names[i], e); return 1; }
    }
    if (![device supportsFamily:MTLGPUFamilyApple7]) { puts("ambient-open: no Apple Silicon Metal device; shaders compiled, skipping GPU dispatch"); return 0; }
    queue = [device newCommandQueue];
    cells = [device newBufferWithLength:ALL_CELLS * 16 options:0];
    points = [device newBufferWithLength:160 * 90 * (48 + 4) options:0];
    depth = texture(W, H, MTLPixelFormatR32Float); light = texture(W, H, MTLPixelFormatR32Uint);
    reflection = texture(W, H, MTLPixelFormatR32Uint); radiance = texture(RW, RH, MTLPixelFormatRG11B10Float);
    dome = texture(16, 8, MTLPixelFormatRGBA16Float);
    { static uint32_t px[RH][RW]; // 0.03 grey: a street in shade
      for (int y = 0; y < RH; y++) for (int x = 0; x < RW; x++) px[y][x] = 0x1ebu | (0x1ebu << 11) | (0x1d7u << 22);
      [radiance replaceRegion:MTLRegionMake2D(0, 0, RW, RH) mipmapLevel:0 withBytes:px bytesPerRow:RW * 4]; }
    sky(1);
    const Camera level = { { 0, 1.7f, 0 }, 0, 0 };
    float with, without, step = 0;

    // Open street: along it, the houses at both sides and the sky between.
    forget(); look(PLACE(STREET), level, 0.6f, 90, NULL);
    expect(openness() > 0.8f, "a street is open", openness());
    render(PLACE(STREET), level); both(0.5f, 0.85f, &with, &without);
    // The middle of a street as wide as its houses are high sees 0.45 of the sky, whose light is 1 here.
    expect(with > 0.3f && with < 0.55f && with > 3 * without, "its ground gets its part of the sky's light", with);
    expect(without < 0.12f, "  which it had not (the share at 0)", without);

    // Night: the dome next to black. Nothing is added, not by one bit.
    sky(0.001f); look(PLACE(STREET), level, 0.6f, 10, NULL);
    render(PLACE(STREET), level); both(0.5f, 0.85f, &with, &without);
    expect(with == without, "night adds nothing", with - without);
    sky(1);

    // Camera down in the street: the ground says nothing, and the place stays open.
    forget(); look(PLACE(STREET), level, 0.6f, 90, NULL);
    look(PLACE(STREET), (Camera){ { 0, 1.7f, 0 }, 0, -1.2f }, 0.6f, 120, NULL);
    expect(openness() > 0.7f, "a camera held down leaves a street open", openness());

    // The roof of a car is not a ceiling.
    look(PLACE(CAR), level, 1.2f, 120, NULL);
    expect(openness() > 0.6f, "a car's roof does not shut the street off", openness());

    // Indoors from the first picture: never lifted.
    const struct { const char *what; Place place; Camera camera; } inside[] = {
        { "a room is not open", PLACE(ROOM), level },
        { "a tunnel is not open", PLACE(TUNNEL), level },
        { "a hall is not open", PLACE(HALL), level },
        { "a room is not open to a camera held down", PLACE(ROOM), { { 0, 1.7f, 0 }, 0, -0.9f } },
    };
    for (int i = 0; i < 4; i++) {
        forget(); look(inside[i].place, inside[i].camera, 1.2f, 90, NULL);
        expect(openness() < 0.15f, inside[i].what, openness());
        render(inside[i].place, inside[i].camera); both(0.5f, 0.85f, &with, &without);
        expect(with <= without + 0.02f, "  and its floor is not lifted", with - without);
    }

    // Out of the street into a room and back: closed within seconds and open again, never by a jump.
    forget(); look(PLACE(STREET), level, 0.6f, 90, NULL);
    step = 0; look(PLACE(ROOM), level, 1.2f, 8, &step);
    expect(openness() > 0.15f, "a room is not closed at once after its door", openness());
    look(PLACE(ROOM), level, 1.2f, 142, &step);
    expect(openness() < 0.15f, "  but is after five seconds", openness());
    look(PLACE(STREET), level, 0.6f, 150, &step);
    expect(openness() > 0.8f, "  and the street is open again after five", openness());
    expect(step < 0.2f, "  by no more than a fifth a picture", step);

    // The same with the camera held down all the way.
    const Camera down = { { 0, 1.7f, 0 }, 0, -0.9f };
    forget(); look(PLACE(STREET), level, 0.6f, 90, NULL);
    look(PLACE(ROOM), down, 1.2f, 180, NULL);
    expect(openness() < 0.25f, "a room entered with the camera held down closes", openness());

    // A quick look from the ground up to the roofs: which way is up is not left a quarter turn off.
    forget(); look(PLACE(STREET), level, 0.6f, 90, NULL);
    look(PLACE(CORNER), (Camera){ { 0, 1.7f, 0 }, 0, -0.7f }, 0.3f, 60, NULL);
    expect(fabsf(up_pitch() + 0.7f) < 0.15f, "the pitch follows from the floor and the walls", up_pitch());
    look(PLACE(CORNER), (Camera){ { 0, 1.7f, 0 }, 0, 0.75f }, 0.1f, 15, NULL);
    expect(fabsf(up_pitch() - 0.75f) < 0.2f, "up is up after a quick look to the roofs", up_pitch());
    look(PLACE(CORNER), level, 0.3f, 30, NULL);
    expect(fabsf(up_pitch()) < 0.2f && openness() > 0.7f, "  and level again after it, the street still open", openness());

    // Reflections may hold their part of that light, outdoors only.
    for (int indoors = 0; indoors < 2; indoors++) {
        Place p = indoors ? (Place)PLACE(ROOM) : (Place)PLACE(STREET);
        forget(); look(p, level, 0.6f, 90, NULL);
        float held[2];
        for (int on = 0; on < 2; on++) {
            static uint32_t px[H][W];
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) px[y][x] = (20u << 27) | (256u << 18) | (256u << 9) | 256u; // 16
            [reflection replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:px bytesPerRow:W * 4];
            uint32_t u[WORDS]; constants(u, on ? 0.55f : 0); u[7] = W; u[8] = H;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            [en setComputePipelineState:kernels[6]];
            [en setBuffer:cells offset:0 atIndex:0]; [en setBuffer:points offset:0 atIndex:1]; [en setBytes:u length:sizeof u atIndex:2];
            [en setTexture:reflection atIndex:0]; [en setTexture:depth atIndex:1];
            [en dispatchThreadgroups:MTLSizeMake((W + 7) / 8, (H + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [en endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            [reflection getBytes:px bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            held[on] = unpack(px[(int)(0.85f * H)][W / 2]);
        }
        if (indoors) expect(held[1] <= held[0] + 0.01f, "a room's reflections are held as before", held[1] - held[0]);
        else expect(held[1] > 1.3f * held[0], "a street's reflections may hold the sky's part", held[1] / held[0]);
    }

    // What it costs here: the passes in a street, with and without (the best of 20).
    forget(); look(PLACE(STREET), level, 0.6f, 60, NULL);
    double ms[2] = { 1e9, 1e9 };
    for (int r = 0; r < 20; r++) for (int on = 0; on < 2; on++) {
        uint32_t u[WORDS]; constants(u, on ? 0.55f : 0); u[7] = W; u[8] = H;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:kernels[3]];
        [en setBuffer:cells offset:0 atIndex:0]; [en setBuffer:points offset:0 atIndex:1]; [en setBytes:u length:sizeof u atIndex:2]; [en setTexture:depth atIndex:1];
        [en dispatchThreadgroups:MTLSizeMake(20, 45, 1) threadsPerThreadgroup:MTLSizeMake(8, 2, 1)]; [en endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        ms[on] = fmin(ms[on], 1000 * (cb.GPUEndTime - cb.GPUStartTime));
    }
    printf("gather: %.3f ms without, %.3f ms with (%s)\n", ms[0], ms[1], device.name.UTF8String);

    if (failed) return 1;
    puts("ambient-open: PASS"); return 0;
} }
OBJC
/usr/bin/clang -mmacosx-version-min=15.0 -O2 -fobjc-arc -iquote "$ROOT/bridge/metal" "$TMP/test.m" -framework Foundation -framework Metal -o "$TMP/test"
"$TMP/test"
