#!/bin/sh
# Descriptor records turned into heap entries by the GPU (bridge/metal/heap-translate.h; test only, the game's path does
# not run it). The arithmetic is checked as plain C on any host, against entries written out by hand and against the
# layout crates/hayt-gpu/src/descriptor/inline.rs has. On an Apple Silicon Mac the kernel then has to write the same
# bytes as the C, slot for slot, and touch nothing else; it prints both times. Skips that part without such a GPU.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
same() { [ -n "$2" ] && [ "$2" = "$3" ] || { echo "heap-translate: $1 is $2 in the header, $3 in the crate"; exit 1; }; }
here() { sed -n "s/^#define $1 \([0-9]*\)u\{0,1\}\$/\1/p" bridge/metal/heap-translate.h; }
there() { sed -n "s/^\(pub(super) \)\{0,1\}const $1: u32 = \([0-9]*\);.*/\2/p" crates/hayt-gpu/src/descriptor/inline.rs; }
for name in KIND_SHIFT CONSTANT PLACED CONSTANT_ADDRESS_BITS PLACED_ADDRESS_BITS; do
    same "$name" "$(here "HT_$name")" "$(there "$name")"
done
grep -q '^const VIEW_TAG: u32 = u32::from_le_bytes(\*b"vVIE");' crates/hayt-gpu/src/descriptor.rs
grep -q '^#define HT_VIEW_TAG 0x45495676u$' bridge/metal/heap-translate.h

cat > "$work/slots.h" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "heap-translate.h"
enum { SLOTS = 32768, STEP = 8, SHAPES = 8, SPANS = 64 };
#define STANDS { 0xf100, 0xf200, 0xf300 }
static const ht_u64 BASE = 0xd49400000ull, PIECE = 1 << 20, GPU = 0x7000000000ull;
typedef struct { ht_u64 lo, hi; } half;
typedef struct { half buffers[SLOTS], textures[SLOTS]; ht_u32 addresses[SLOTS][4], strides[SLOTS]; ht_u64 made[SLOTS]; unsigned char became[SLOTS]; ht_u32 counts[4]; } heap;

static void shapes_of(ht_shape *s)
{
    memset(s, 0, SHAPES * sizeof *s);
    s[1] = (ht_shape){ .metal_offset = 0x40, .metal_size = 0x1000, .host_offset = 0x44, .records = 7, .stride = 16, .stand = 1, .flags = HT_PLAIN | HT_HAS_HOST };
    s[2] = (ht_shape){ .metal_size = 0x200, .stride = 4, .stand = 2, .flags = HT_PLAIN };
    s[3] = (ht_shape){ .metal_size = 0x200, .stride = 4 };                                  // a typed view or a texture
    s[5] = (ht_shape){ .metal_size = 3 * (1ull << 20), .stride = 4, .flags = HT_PLAIN };     // longer than any span
}
// Every fourth piece of memory is none of the GPU's.
static ht_u32 spans_of(ht_span *s)
{
    ht_u32 n = 0;
    for (ht_u32 i = 0; i < SPANS; i++) if (i % 4 != 3) s[n++] = (ht_span){ BASE + i * PIECE, PIECE, GPU + i * 2 * PIECE };
    return n;
}
static ht_u32 next(ht_u32 *x) { *x ^= *x << 13; *x ^= *x >> 17; return *x ^= *x << 5; }
static void records_of(ht_u32 *r, ht_u32 *may, ht_u32 seed)
{
    memset(r, 0, SLOTS * STEP * sizeof *r);
    memset(may, 0xff, SLOTS / 8);
    for (ht_u32 i = 0; i < SLOTS; i++, r += STEP) {
        const ht_u32 what = next(&seed) % 16;
        const ht_u64 va = BASE + (next(&seed) % (SPANS * (ht_u32)PIECE) & ~255u);
        if (what == 0) continue;                                                            // never written
        r[0] = what == 1 ? 0x12345678u : HT_VIEW_TAG;                                       // no record of ours
        const ht_u64 payload = what < 9 ? va | (ht_u64)(next(&seed) % 0x7fff) << 47 : va | (ht_u64)(next(&seed) % (SHAPES + 2)) << 40;
        const ht_u32 kind = what < 9 ? HT_CONSTANT : what < 15 ? HT_PLACED : 0;
        r[1] = (ht_u32)payload;
        r[2] = kind << HT_KIND_SHIFT | ((ht_u32)(payload >> 32) & 0x3fffffffu);
        if (next(&seed) % 32 == 0) may[i >> 5] &= ~(1u << (i & 31));
    }
}
// What the kernel does, in C.
static void run(heap *h, const ht_params *p, const ht_u32 *records, const ht_u32 *may, const ht_shape *shapes, const ht_span *spans)
{
    for (ht_u32 slot = p->first; slot < p->first + p->count; slot++) {
        const ht_u32 *r = records + (size_t)slot * p->record_words;
        const ht_u64 key = r[0] == HT_VIEW_TAG ? (ht_u64)r[2] << 32 | r[1] : 0;
        ht_u32 what = HT_LEFT;
        if (h->made[slot] == key) what = HT_SAME;
        else if (key && may[slot >> 5] >> (slot & 31) & 1) {
            const ht_named n = ht_decode(r[1], r[2]);
            ht_shape shape = { 0 };
            if (n.kind == HT_PLACED && n.shape < p->shapes) shape = shapes[n.shape];
            const ht_entry e = ht_translate(n, shape, spans, p->spans, p->stand[shape.stand < 2 ? shape.stand : 2]);
            if (e.done) {
                h->buffers[slot] = (half){ e.gpu, e.bytes };
                h->textures[slot] = (half){ e.view, e.bytes };
                memcpy(h->addresses[slot], e.words, 16);
                h->strides[slot] = e.stride;
                h->made[slot] = key;
                what = HT_WRITTEN;
            }
        }
        h->became[slot] = (unsigned char)what;
        h->counts[what]++;
    }
}
C

cat > "$work/plain.c" <<'C'
#include "slots.h"
static int bad;
#define IS(what, want) do { const ht_u64 got = (what), as = (want); if (got != as) { printf("line %d: %s is %#llx, not %#llx\n", __LINE__, #what, (unsigned long long)got, (unsigned long long)as); bad = 1; } } while (0)
static heap h, before;
static ht_u32 records[SLOTS * STEP], may[SLOTS / 32];
int main(void)
{
    ht_shape shapes[SHAPES];
    ht_span spans[SPANS];
    const ht_shape none = { 0 };
    shapes_of(shapes);
    const ht_u32 n = spans_of(spans);

    // The records inline.rs's own test has.
    const struct { ht_u32 i, generation; ht_u64 va, bytes; } known[] = {
        { 0x49401200, 0x4080000d, 0xd49401200, 256 }, { 0x49401200, 0x6040000d, 0xd49401200, 1 << 15 },
        { 0xffffffff, 0x5fffffff, (1ull << 47) - 1, (1 << 14) - 1 }, { 0x1000, 0x7fff8000, 0x1000, (1 << 22) - 256 },
    };
    for (size_t k = 0; k < sizeof known / sizeof *known; k++) {
        const ht_named v = ht_decode(known[k].i, known[k].generation);
        IS(v.kind, HT_CONSTANT); IS(v.va, known[k].va); IS(v.bytes, known[k].bytes);
    }
    const ht_named placed = ht_decode(0x49400000, 0x8000050d);
    IS(placed.kind, HT_PLACED); IS(placed.va, 0xd49400000); IS(placed.shape, 5);

    ht_entry e = ht_translate(ht_decode(0x49401200, 0x4080000d), none, spans, n, 0xf100);
    IS(e.done, 1); IS(e.gpu, GPU + 0x1200); IS(e.view, 0xf100); IS(e.bytes, 256); IS(e.stride, 4); IS(e.words[0] | e.words[1] | e.words[2] | e.words[3], 0);
    e = ht_translate(ht_decode(0x49500000, 0x8000010d), shapes[1], spans, n, 0xf200);
    IS(e.done, 1); IS(e.gpu, GPU + 2 * PIECE + 0x40); IS(e.bytes, 0x1000); IS(e.stride, 16);
    IS(e.words[0], 0x49500044); IS(e.words[1], 0xd); IS(e.words[2], 7); IS(e.words[3], 0);
    IS(ht_translate(placed, shapes[5], spans, n, 0).done, 0);                  // cut short
    IS(ht_translate(placed, shapes[3], spans, n, 0).done, 0);                  // not plain
    IS(ht_translate(ht_decode(5, 9), none, spans, n, 0).done, 0);              // a table entry
    IS(ht_translate(ht_decode(5, 0xc0000000), none, spans, n, 0).done, 0);     // a mip handle
    IS(ht_translate(ht_decode(0, 0x40000000), none, spans, n, 0).done, 0);     // null

    IS(ht_place(spans, 0, BASE, 1), 0);
    IS(ht_place(spans, n, BASE - 1, 1), 0);
    IS(ht_place(spans, n, BASE, 0), GPU);
    IS(ht_place(spans, n, BASE, PIECE), GPU);
    IS(ht_place(spans, n, BASE + 1, PIECE), 0);
    IS(ht_place(spans, n, BASE + PIECE - 1, 1), GPU + PIECE - 1);
    IS(ht_place(spans, n, BASE + PIECE - 1, 2), 0);            // the next span is another piece of the GPU's memory
    IS(ht_place(spans, n, BASE + 3 * PIECE, 0), 0);
    IS(ht_place(spans, n, BASE + 63 * PIECE, 1), 0);
    IS(ht_place(spans, n, BASE + 62 * PIECE + 5, 1), GPU + 124 * PIECE + 5);

    // A heap made, then the same again: nothing changes; then others in the middle: nothing outside changes.
    ht_params p = { .stand = STANDS, .count = SLOTS, .record_words = STEP, .spans = n, .shapes = SHAPES };
    records_of(records, may, 1);
    run(&h, &p, records, may, shapes, spans);
    IS(h.counts[0] + h.counts[1] + h.counts[2], SLOTS);
    IS(h.counts[HT_WRITTEN] > SLOTS / 8, 1); IS(h.counts[HT_LEFT] > SLOTS / 8, 1); IS(h.counts[HT_SAME] > SLOTS / 32, 1);
    before = h;
    run(&h, &p, records, may, shapes, spans);
    IS(h.counts[HT_WRITTEN], before.counts[HT_WRITTEN]);
    IS(memcmp(h.buffers, before.buffers, offsetof(heap, became)), 0);
    records_of(records, may, 2);
    p.first = 1000; p.count = 3000;
    before = h;
    run(&h, &p, records, may, shapes, spans);
    IS(memcmp(h.buffers, before.buffers, 1000 * sizeof(half)), 0);
    IS(memcmp(h.buffers + 4000, before.buffers + 4000, (SLOTS - 4000) * sizeof(half)), 0);
    IS(memcmp(h.buffers + 1000, before.buffers + 1000, 3000 * sizeof(half)) != 0, 1);
    return bad;
}
C
"${CC:-clang}" -std=gnu11 -O1 -Wall -Wextra -Werror -include stddef.h -Ibridge/metal -I"$work" "$work/plain.c" -o "$work/plain"
"$work/plain"
echo "heap-translate: the arithmetic passed"
if [ "$(uname)" != Darwin ]; then
    echo "heap-translate: no macOS; the kernel was not run"
    exit 0
fi

cat > "$work/kernel.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include "slots.h"
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || ![d supportsFamily:MTLGPUFamilyApple7]) { puts("heap-translate: no Apple Silicon GPU; the kernel was not run"); return 0; }
        NSError *err = nil;
        NSString *text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = text ? [d newLibraryWithSource:text options:nil error:&err] : nil;
        id<MTLFunction> f = [lib newFunctionWithName:@"heap_translate"];
        id<MTLComputePipelineState> pipe = f ? [d newComputePipelineStateWithFunction:f error:&err] : nil;
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!pipe || !q) { printf("heap-translate: no pipeline: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLBuffer> (^room)(size_t) = ^(size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> records = room(SLOTS * STEP * 4), may = room(SLOTS / 8), shapes = room(SHAPES * sizeof(ht_shape)), spans = room(SPANS * sizeof(ht_span)), out = room(sizeof(heap));
        heap *want = calloc(1, sizeof *want), *got = out.contents;
        shapes_of(shapes.contents);
        ht_params p = { .stand = STANDS, .record_words = STEP, .spans = spans_of(spans.contents), .shapes = SHAPES };
        double gpu = 0, cpu = 0, whole = 0;
        int rounds = 0;
        for (ht_u32 seed = 1; seed <= 12; seed++) {
            if (seed % 4) records_of(records.contents, may.contents, seed);                     // each fourth: nothing new
            p.first = seed % 3 ? 0 : 777; p.count = seed % 3 ? SLOTS : 5001;
            memset(got->counts, 0, sizeof got->counts);
            memset(want->counts, 0, sizeof want->counts);
            const double t0 = now();
            run(want, &p, records.contents, may.contents, shapes.contents, spans.contents);
            const double t1 = now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setBytes:&p length:sizeof p atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b in @[records, may, shapes, spans]) [e setBuffer:b offset:0 atIndex:at++];
            const size_t offsets[] = { offsetof(heap, buffers), offsetof(heap, textures), offsetof(heap, addresses), offsetof(heap, strides), offsetof(heap, made), offsetof(heap, became), offsetof(heap, counts) };
            for (size_t i = 0; i < 7; i++) [e setBuffer:out offset:offsets[i] atIndex:at++];
            [e dispatchThreads:MTLSizeMake(p.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const double t2 = now();
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("heap-translate: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
            if (memcmp(want, got, sizeof *want)) {
                for (int i = 0; i < SLOTS; i++)
                    if (want->became[i] != got->became[i] || memcmp(&want->buffers[i], &got->buffers[i], sizeof(half))) { printf("heap-translate: round %u, slot %d: %d on the CPU, %d on the GPU\n", seed, i, want->became[i], got->became[i]); break; }
                puts("heap-translate: the GPU's heap is another");
                return 1;
            }
            if (p.count == SLOTS && seed % 4) { rounds++; cpu += t1 - t0; whole += t2 - t1; gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; }
        }
        printf("heap-translate: PASS; %d slots on %s: %.3f ms on one CPU thread (the arithmetic alone), %.3f ms on the GPU, %.3f ms with its round trip\n", SLOTS, d.name.UTF8String, cpu / rounds, gpu / rounds, whole / rounds);
        free(want);
        return 0;
    }
}
OBJC
clang -fobjc-arc -std=gnu11 -O2 -Wall -Wextra -mmacosx-version-min=15.0 -Ibridge/metal -I"$work" -framework Foundation -framework Metal "$work/kernel.m" -o "$work/kernel"
MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" "$work/kernel" bridge/metal/heap-translate.h
