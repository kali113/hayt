#!/bin/sh
# Adapted from earlier GPL-3.0-or-later projects (see NOTICE), changed for Hayt.
# The bridge's heaps for streamed textures and their emptying (HAYT_METAL_HEAP_COMPACT; bridge/metal/heap-pools.h,
# heap-prune.h and heap-empty.h as they are) over this Mac's Metal, with no game files and no Wine:
#   churn: a made-up session's textures come and go; with nearly empty heaps emptied less is unused, and all goes back.
#   card:  textures are moved while three frames in flight read them through a table of ids, as the layer does it (copy,
#          then the table written by the GPU, the old texture let go once the GPU is done): every level read keeps its
#          value, in every frame and in the end.
# SEED=<n> for another run.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-heap-compact.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
sed '/^\/\/ Opt-in private MTLHeap pool/,$d' "$ROOT/bridge/metal/heap-pools.h" > "$TMP/pools.h"
grep -q 'include "heap-empty.h"' "$TMP/pools.h"
cat > "$TMP/check.m" <<'C'
#import <Metal/Metal.h>
#include <math.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CHECK(ok, ...) do { if (!(ok)) { fprintf(stderr, "heap-compact: line %d: ", __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)
typedef uint64_t u64;
typedef int NTSTATUS;
// What the headers find before them in the bridge.
static id<MTLDevice> device;
static NSMutableArray<id<MTLHeap>> *tex_heaps, *mip_heaps, *rt_heaps, *buf_heaps;
static _Atomic uintptr_t emptying;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT, buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic u64 tex_heap_free_gen = 1;
static id<MTLResidencySet> resident;
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void make_resident(id<MTLAllocation> r) { if (resident) { [resident addAllocation:r]; [resident commit]; } }
static void unresident(id<MTLAllocation> r) { if (resident) { [resident removeAllocation:r]; [resident commit]; } }
static void say_memory(const char *when) { (void)when; }
static void tex_census_say(void) {}
#include "pools.h"

static u64 seed = 0x9e3779b97f4a7c15;
static u64 rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
static double part(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static u64 address(id object) { return (u64)(uintptr_t)(__bridge void *)object; }
static void prune(void) { os_unfair_lock_lock(&tex_heap_lock); prune_heap_pool_locked(mip_heaps, 0); os_unfair_lock_unlock(&tex_heap_lock); }
static void figures(double *size, double *used)
{
    *size = *used = 0;
    for (id<MTLHeap> h in mip_heaps) { *size += h.size; *used += h.usedSize; }
}
static MTLTextureDescriptor *describe(MTLPixelFormat format, NSUInteger width, NSUInteger height)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:YES];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead;
    return d;
}

enum { MOST = 40000 };
static __strong id<MTLTexture> live[MOST];
static double until[MOST];
static u64 list[MOST], alone[4];
static int next_alone;
static u64 moved, moved_bytes, emptied, stuck;

// Up to `most` of the `n` live textures that lie in the heap being emptied, one chosen first where there is none, as
// crates/hayt-gpu/src/mips/compact.rs does it: `move` puts the new one in the place of live[i].
static void empty_some(int n, u64 unused, int most, void (^move)(int i, id<MTLTexture> to))
{
    struct heap_empty_args a = { .op = 0, .list = (u64)(uintptr_t)alone, .count = 4, .unused = unused, .below = 80 };
    if (!atomic_load(&emptying)) heap_empty(&a);
    u64 heap = atomic_load(&emptying), bytes = 0;
    if (!heap) return;
    for (int i = 0; i < n; i++) list[i] = address(live[i]);
    a = (struct heap_empty_args){ .op = 1, .list = (u64)(uintptr_t)list, .count = (u64)n };
    heap_empty(&a);
    u64 inside = 0;
    for (int i = 0; i < n; i++) inside += address(live[i].heap) == heap;
    CHECK(a.count == inside, "%llu of the heap's %llu textures were found", a.count, inside);
    for (int i = 0; i < n && most && bytes < 1 << 20; i++) {
        id<MTLTexture> x = live[i];
        if (address(x.heap) != heap) continue;
        u64 heaps = mip_heaps.count;
        id<MTLTexture> y = alloc_private_texture(describe(x.pixelFormat, x.width, x.height), 2);
        CHECK(mip_heaps.count == heaps, "a heap was made for a move");
        if (!y) {
            alone[next_alone++ % 4] = heap;
            a.op = 3;
            heap_empty(&a);
            stuck++;
            return;
        }
        CHECK(address(y.heap) != heap && y.allocatedSize == x.allocatedSize, "moved to the heap it lay in, or not alike");
        moved++; moved_bytes += y.allocatedSize; bytes += y.allocatedSize; most--; inside--;
        move(i, y);
    }
    if (inside) return;
    // Nothing shown lies in it; it goes when nothing at all does.
    a.op = 2;
    heap_empty(&a);
    if (a.used) return;
    a.op = 3;
    heap_empty(&a);
    CHECK(!atomic_load(&emptying), "it is still being emptied");
    for (id<MTLHeap> h in mip_heaps) CHECK(h.usedSize, "an empty heap was kept");
    emptied++;
}

// The live size and mix of a session's streamed textures: 1.3 GiB, of which a fifth stays long. Unused MiB on average.
static double churn(int empties)
{
    enum { STEPS = 60000 };
    static const NSUInteger widths[] = { 64, 128, 256, 512, 1024, 2048 };
    static const double shares[] = { .16, .46, .75, .93, .99, 1 };
    int n = 0;
    u64 held = 0, samples = 0;
    double size = 0, used = 0, peak = 0;
    moved = moved_bytes = emptied = stuck = 0;
    for (int step = 0; step < STEPS; step++) @autoreleasepool {
        double want = (1.30 + 0.15 * sin(step / 9000.0)) * 1073741824.0;
        for (int k = 0; k < 6 && n; k++) {
            int i = (int)(rnd() % (u64)n);
            if (until[i] >= step && held <= want) continue;
            held -= live[i].allocatedSize;
            live[i] = live[n - 1]; until[i] = until[n - 1]; live[--n] = nil;
            atomic_fetch_add(&tex_heap_free_gen, 1); // as `release` does
        }
        if (step % 64 == 0) prune();
        if (empties && step % 8 == 0) empty_some(n, 96 << 20, 8, ^(int i, id<MTLTexture> to) { live[i] = to; atomic_fetch_add(&tex_heap_free_gen, 1); });
        for (int q = held < want * 0.97 ? 3 : 1; q > 0 && n < MOST; q--) {
            double r = part();
            int w = 0;
            while (r > shares[w]) w++;
            u64 shut = atomic_load(&emptying);
            id<MTLTexture> x = alloc_private_texture(describe(rnd() % 3 ? MTLPixelFormatBC7_RGBAUnorm : MTLPixelFormatBC1_RGBA, widths[w], rnd() % 5 ? widths[w] : widths[w] / 2), 1);
            CHECK(x && x.heap, "no texture");
            CHECK(!shut || atomic_load(&emptying) != shut || address(x.heap) != shut, "placed in the heap that is being emptied");
            live[n] = x;
            until[n++] = step + (part() < .3 ? 20000 : 1500) * -log(part() + 1e-12);
            held += x.allocatedSize;
        }
        if (step > STEPS / 3 && step % 200 == 0) {
            double s, u;
            figures(&s, &u);
            size += s; used += u; samples++;
            if (s > peak) peak = s;
        }
    }
    double unused = (size - used) / samples / 1048576;
    printf("churn, %s: %.0f MiB, used %.0f, unused %.0f, peak %.0f", empties ? "emptied" : "as before", size / samples / 1048576, used / samples / 1048576, unused, peak / 1048576);
    if (empties) printf("; %llu moved (%llu MiB), %llu heaps emptied, %llu left alone", moved, moved_bytes >> 20, emptied, stuck);
    puts("");
    while (n) live[--n] = nil;
    struct heap_empty_args a = { .op = 3 };
    heap_empty(&a);
    CHECK(mip_heaps.count == 0, "%lu heaps are still there", (unsigned long)mip_heaps.count);
    return unused;
}

// Every texture's value at a level is its own number and the level. The table of ids is what a shader finds them by.
static NSString *const SHADER = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Slot { texture2d<uint, access::read> t; };\n"
    "kernel void look(device const Slot *slots [[buffer(0)]], device const uint *own [[buffer(1)]],\n"
    "                 device atomic_uint *wrong [[buffer(2)]], constant uint &frame [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint levels = slots[i].t.get_num_mip_levels();\n"
    "    for (uint l = 0; l < levels; l++) {\n"
    "        uint2 size(slots[i].t.get_width(l), slots[i].t.get_height(l));\n"
    "        for (uint k = 0; k < 4; k++) {\n"
    "            uint2 at = uint2(frame * 37 + k * 101 + i, frame * 53 + k * 211) % size;\n"
    "            if (slots[i].t.read(at, l).x != own[i] * 16 + l) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";

static id<MTLBuffer> shared(NSUInteger length) { return [device newBufferWithLength:length options:MTLResourceStorageModeShared]; }

static void card(void)
{
    if (device.argumentBuffersSupport != MTLArgumentBuffersTier2) { puts("card: no argument buffers of tier 2, skipped"); return; }
    enum { FRAMES = 900, FLIGHT = 3, ALL = 1200 };
    NSError *error = nil;
    resident = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
    // A virtual Mac gives none: then each frame names the heaps itself (useHeap).
    if (!resident) puts("card: no residency set, the heaps are named to each pass");
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (resident) [queue addResidencySet:resident];
    id<MTLLibrary> library = [device newLibraryWithSource:SHADER options:nil error:&error];
    CHECK(library, "%s", error.description.UTF8String);
    id<MTLComputePipelineState> look = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"look"] error:&error];
    CHECK(look, "%s", error.description.UTF8String);
    id<MTLFence> fence = [device newFence];
    id<MTLBuffer> table = shared(ALL * 8), wrong = shared(4);
    __strong id<MTLCommandBuffer> flight[FLIGHT] = { nil };
    // What frame f replaced: let go once the GPU has run f.
    NSMutableArray<id<MTLTexture>> *grave[FLIGHT];
    for (int i = 0; i < FLIGHT; i++) grave[i] = [NSMutableArray new];
    static uint32_t own[ALL];
    static const NSUInteger widths[] = { 64, 64, 128, 128, 128, 256, 256, 512 };
    uint32_t number = 0;
    int n = 0, kept = ALL;
    double size = 0, used = 0, before = 0;
    moved = moved_bytes = emptied = stuck = 0;
    memset(alone, 0, sizeof alone);
    for (int frame = 0; frame < FRAMES; frame++) @autoreleasepool {
        int at = frame % FLIGHT;
        if (flight[at]) {
            [flight[at] waitUntilCompleted];
            CHECK(flight[at].status == MTLCommandBufferStatusCompleted, "%s", flight[at].error.description.UTF8String);
            [grave[at] removeAllObjects];
            atomic_fetch_add(&tex_heap_free_gen, 1);
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit waitForFence:fence];
        // The ids this frame writes, behind the copies, by the GPU: frames in flight still read the table.
        NSMutableIndexSet *shows = [NSMutableIndexSet new];
        if (frame % 100 == 0) memset(alone, 0, sizeof alone); // tried again, as after a while in the layer
        // Two thirds in, most go and no more come.
        if (frame == FRAMES * 2 / 3) {
            figures(&size, &used);
            before = (size - used) / 1048576;
            kept = ALL / 5;
            while (n > kept) { [grave[at] addObject:live[--n]]; live[n] = nil; }
        }
        int come = n < kept ? 24 : kept == ALL ? 6 : 0;
        for (int k = 0; k < come; k++) {
            int i = n < kept ? n++ : (int)(rnd() % (u64)n);
            NSUInteger width = widths[rnd() % 8];
            id<MTLTexture> x = alloc_private_texture(describe(MTLPixelFormatR32Uint, width, width), 1);
            CHECK(x, "no texture");
            if (live[i]) [grave[at] addObject:live[i]];
            live[i] = x;
            own[i] = ++number;
            NSUInteger row = width * 4;
            id<MTLBuffer> from = shared(row * width * 2);
            NSUInteger offset = 0;
            for (NSUInteger l = 0; l < x.mipmapLevelCount; l++) {
                NSUInteger w = MAX(width >> l, 1u), bytes = w * w * 4;
                uint32_t *texels = (uint32_t *)((char *)from.contents + offset);
                for (NSUInteger t = 0; t < w * w; t++) texels[t] = own[i] * 16 + (uint32_t)l;
                [blit copyFromBuffer:from sourceOffset:offset sourceBytesPerRow:w * 4 sourceBytesPerImage:bytes sourceSize:MTLSizeMake(w, w, 1)
                           toTexture:x destinationSlice:0 destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
                offset = (offset + bytes + 255) & ~(NSUInteger)255;
            }
            [shows addIndex:(NSUInteger)i];
        }
        [blit updateFence:fence];
        [blit endEncoding];
        // A move may take a texture this frame has filled: behind that, as the ops' queue has it.
        blit = [commands blitCommandEncoder];
        [blit waitForFence:fence];
        NSMutableArray<id<MTLTexture>> *let_go = grave[at];
        empty_some(n, 24 << 20, 8, ^(int i, id<MTLTexture> to) {
            for (NSUInteger l = 0; l < to.mipmapLevelCount; l++)
                [blit copyFromTexture:live[i] sourceSlice:0 sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(MAX(to.width >> l, 1u), MAX(to.height >> l, 1u), 1)
                            toTexture:to destinationSlice:0 destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
            [let_go addObject:live[i]];
            live[i] = to;
            [shows addIndex:(NSUInteger)i];
        });
        if (shows.count) {
            id<MTLBuffer> ids = shared(shows.count * 8);
            __block NSUInteger k = 0;
            [shows enumerateIndexesUsingBlock:^(NSUInteger i, BOOL *stop) {
                (void)stop;
                ((u64 *)ids.contents)[k] = live[i].gpuResourceID._impl;
                [blit copyFromBuffer:ids sourceOffset:k * 8 toBuffer:table destinationOffset:i * 8 size:8];
                k++;
            }];
        }
        [blit updateFence:fence];
        [blit endEncoding];
        id<MTLBuffer> numbers = shared(ALL * 4);
        memcpy(numbers.contents, own, sizeof own);
        uint32_t f = (uint32_t)frame;
        id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
        [compute waitForFence:fence];
        if (!resident) for (id<MTLHeap> h in mip_heaps) [compute useHeap:h];
        [compute setComputePipelineState:look];
        [compute setBuffer:table offset:0 atIndex:0];
        [compute setBuffer:numbers offset:0 atIndex:1];
        [compute setBuffer:wrong offset:0 atIndex:2];
        [compute setBytes:&f length:4 atIndex:3];
        [compute dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [compute updateFence:fence];
        [compute endEncoding];
        [commands commit];
        flight[at] = commands;
    }
    for (int i = 0; i < FLIGHT; i++) {
        [flight[i] waitUntilCompleted];
        CHECK(flight[i].status == MTLCommandBufferStatusCompleted, "%s", flight[i].error.description.UTF8String);
        [grave[i] removeAllObjects];
        flight[i] = nil;
    }
    CHECK(*(uint32_t *)wrong.contents == 0, "%u reads found another texture's value", *(uint32_t *)wrong.contents);
    // Every texel of what is left.
    for (int i = 0; i < n; i++) @autoreleasepool {
        id<MTLTexture> x = live[i];
        id<MTLBuffer> to = shared(x.width * x.height * 4);
        for (NSUInteger l = 0; l < x.mipmapLevelCount; l++) {
            NSUInteger w = MAX(x.width >> l, 1u);
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            [blit copyFromTexture:x sourceSlice:0 sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, w, 1)
                         toBuffer:to destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * w * 4];
            [blit endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            for (NSUInteger t = 0; t < w * w; t++) CHECK(((uint32_t *)to.contents)[t] == own[i] * 16 + l, "texture %d, level %lu is not its own", i, (unsigned long)l);
        }
    }
    prune();
    figures(&size, &used);
    double after = (size - used) / 1048576;
    printf("card: %d textures left, %llu moved (%llu MiB), %llu heaps emptied, %llu left alone; unused %.0f MiB before most went, %.0f after; every value its own\n", n, moved, moved_bytes >> 20, emptied, stuck, before, after);
    CHECK(moved > 50 && emptied > 0, "nothing was moved");
    CHECK(after <= 48, "%.0f MiB are still unused", after);
    while (n) live[--n] = nil;
    prune();
    CHECK(mip_heaps.count == 0, "%lu heaps are still there", (unsigned long)mip_heaps.count);
}

int main(int argc, char **argv)
{
    device = MTLCreateSystemDefaultDevice();
    if (!device) { puts("no Metal device: skipped"); return 0; }
    u64 first = seed ^= (argc > 1 ? strtoull(argv[1], NULL, 10) : 0) * 0x2545f4914f6cdd1dull;
    double as_before = churn(0);
    seed = first;
    double with = churn(1);
    CHECK(emptied > 0 && with < as_before, "nothing was gained");
    card();
    return 0;
}
C
/usr/bin/clang -O2 -fobjc-arc -Wall -Wextra -Wno-unused-function -Wno-sign-compare -mmacosx-version-min=15.0 -iquote "$TMP" -iquote "$ROOT/bridge/metal" \
    -framework Metal -framework Foundation "$TMP/check.m" -o "$TMP/check"
HAYT_METAL_TEX_HEAP_MB=16 HAYT_METAL_TEX_HEAP_CACHE=1 "$TMP/check" "${SEED:-0}"
HAYT_METAL_TEX_HEAP_MB=16 HAYT_METAL_TEX_HEAP_CACHE=0 "$TMP/check" "${SEED:-1}"
echo "heap-compact: PASS"
