// Descriptor records turned into heap entries by the GPU. TEST ONLY: the bridge does not include this file and nothing in
// the game's path runs it. tools/tests/heap-translate.sh checks it, and docs/metal/GPU_DESCRIPTORS.md says why it is not
// wired up.
//
// A record is the tag and two words that name the view (crates/hayt-gpu/src/descriptor/inline.rs). Two kinds can be read
// without a table of the CPU's: a constant buffer view, whole, and a view of placed memory, its address and the number of
// its shape. For those that show plain buffers this writes what MetalHeap::try_write_inline_plain_buffer_in_stripe writes:
// both 16-byte halves of the entry, the view address and the stride. Every other record is left to the CPU, untouched and
// counted, and so is any whose memory is not whole inside one span the caller lists.
//
// What the caller has to have done on the CPU before, for every slot it sets in `may` (the GPU can do none of it):
//  - the slot shows no texture, typed view or acceleration structure, and has no late entry or unfinished forget;
//  - every span listed is pinned for the submission, its pages are named for computed addresses, and its use by the slot's
//    chunk is noted, so that the entry goes when the memory does.
// And after: `made` is what the slot was made from as the GPU left it, which the CPU may read once the pass has ended.
// The pass goes before all work of its submission that reads the heap, with a barrier between, and never beside work
// already submitted that reads the same slots.
//
// The arithmetic is plain C as well as Metal, so any host can test it. No Apple GPU family is special here; not measured.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef ulong ht_u64;
typedef uint ht_u32;
#define HT_SPANS const device ht_span *
#define HT_FN static inline
#else
#include <stdint.h>
typedef uint64_t ht_u64;
typedef uint32_t ht_u32;
#define HT_SPANS const ht_span *
#define HT_FN static inline
#endif

// These are inline.rs's and descriptor.rs's; the test compares them.
#define HT_VIEW_TAG 0x45495676u
#define HT_KIND_SHIFT 30
#define HT_CONSTANT 1u
#define HT_PLACED 2u
#define HT_CONSTANT_ADDRESS_BITS 47
#define HT_PLACED_ADDRESS_BITS 40

// What became of a slot.
#define HT_SAME 0u      // the record it was made from
#define HT_WRITTEN 1u
#define HT_LEFT 2u      // the CPU's

// Title memory the GPU sees in one piece. Sorted by address, none over another.
typedef struct { ht_u64 va, len, gpu; } ht_span;

// A shape's PlacedBufferMeta. Shapes that are no plain buffer have no HT_PLAIN.
#define HT_PLAIN 1u
#define HT_HAS_HOST 2u
typedef struct {
    ht_u64 metal_offset, metal_size, host_offset;
    ht_u32 records, stride, stand, flags;
} ht_shape;

typedef struct {
    ht_u64 stand[3];            // the stand-in texture buffers' ids: float, unsigned, signed
    ht_u32 first, count;        // slots
    ht_u32 record_words;        // from one record to the next
    ht_u32 spans, shapes;
    ht_u32 pad;
} ht_params;

typedef struct {
    ht_u64 gpu, view, bytes;
    ht_u32 words[4];
    ht_u32 stride;
    ht_u32 done;                // 0: the CPU's
} ht_entry;

typedef struct { ht_u64 va, bytes; ht_u32 shape; ht_u32 kind; } ht_named;

HT_FN ht_named ht_decode(ht_u32 index, ht_u32 generation)
{
    ht_named n;
    const ht_u64 payload = (ht_u64)(generation & ((1u << HT_KIND_SHIFT) - 1u)) << 32 | (ht_u64)index;
    n.kind = generation >> HT_KIND_SHIFT;
    n.va = 0; n.bytes = 0; n.shape = 0;
    if (n.kind == HT_CONSTANT) {
        const ht_u32 code = (ht_u32)(payload >> HT_CONSTANT_ADDRESS_BITS);
        n.va = payload & (((ht_u64)1 << HT_CONSTANT_ADDRESS_BITS) - 1);
        n.bytes = code >> 14 ? (ht_u64)(code & 0x3fffu) << 8 : (ht_u64)code;
    } else if (n.kind == HT_PLACED) {
        n.va = payload & (((ht_u64)1 << HT_PLACED_ADDRESS_BITS) - 1);
        n.shape = (ht_u32)(payload >> HT_PLACED_ADDRESS_BITS);
    }
    return n;
}

// The GPU address of `bytes` bytes at `va`, 0 unless one span holds them all.
HT_FN ht_u64 ht_place(HT_SPANS spans, ht_u32 n, ht_u64 va, ht_u64 bytes)
{
    ht_u32 lo = 0, hi = n;
    while (lo < hi) {
        const ht_u32 mid = lo + (hi - lo) / 2;
        if (spans[mid].va <= va) lo = mid + 1; else hi = mid;
    }
    if (!lo) return 0;
    const ht_u64 into = va - spans[lo - 1].va, len = spans[lo - 1].len;
    const ht_u64 need = bytes ? bytes : 1;
    if (into >= len || need > len - into) return 0;
    return spans[lo - 1].gpu + into;
}

// The entry of the view `n` names; `shape` is its shape's, used for a placed view alone.
HT_FN ht_entry ht_translate(ht_named n, ht_shape shape, HT_SPANS spans, ht_u32 spans_n, ht_u64 stand)
{
    ht_entry e;
    e.gpu = 0; e.view = stand; e.bytes = n.bytes; e.stride = 4; e.done = 0;
    e.words[0] = 0; e.words[1] = 0; e.words[2] = 0; e.words[3] = 0;
    ht_u64 va = n.va;
    if (n.kind == HT_PLACED) {
        if (!(shape.flags & HT_PLAIN)) return e;
        va = n.va + shape.metal_offset;
        e.bytes = shape.metal_size;
        e.stride = shape.stride;
        e.words[2] = shape.records;
        if (shape.flags & HT_HAS_HOST) {
            const ht_u64 host = n.va + shape.host_offset;
            e.words[0] = (ht_u32)host;
            e.words[1] = (ht_u32)(host >> 32) & 0xffffu;
        }
    } else if (n.kind != HT_CONSTANT) {
        return e;
    }
    if (va < 0x10000 || va < n.va) return e;        // no memory of the title's
    e.gpu = ht_place(spans, spans_n, va, e.bytes);
    if (e.bytes > 0xffffffffull) e.bytes = 0xffffffffull;
    e.done = e.gpu != 0;
    return e;
}

#ifdef __METAL_VERSION__
kernel void heap_translate(constant ht_params &p [[buffer(0)]],
                           const device uint *records [[buffer(1)]],
                           const device uint *may [[buffer(2)]],
                           const device ht_shape *shapes [[buffer(3)]],
                           const device ht_span *spans [[buffer(4)]],
                           device ulong2 *buffers [[buffer(5)]],
                           device ulong2 *textures [[buffer(6)]],
                           device uint4 *addresses [[buffer(7)]],
                           device uint *strides [[buffer(8)]],
                           device ulong *made [[buffer(9)]],
                           device uchar *became [[buffer(10)]],
                           device metal::atomic_uint *counts [[buffer(11)]],
                           uint at [[thread_position_in_grid]])
{
    if (at >= p.count) return;
    const uint slot = p.first + at;
    const device uint *r = records + (ulong)slot * p.record_words;
    const uint tag = r[0], index = r[1], generation = r[2];
    const ulong key = tag == HT_VIEW_TAG ? (ulong)generation << 32 | index : 0;
    uint what = HT_LEFT;
    if (made[slot] == key) {
        what = HT_SAME;
    } else if (key && (may[slot >> 5] >> (slot & 31) & 1)) {
        const ht_named n = ht_decode(index, generation);
        ht_shape shape = {};
        if (n.kind == HT_PLACED && n.shape < p.shapes) shape = shapes[n.shape];
        const ht_entry e = ht_translate(n, shape, spans, p.spans, p.stand[metal::min(shape.stand, 2u)]);
        if (e.done) {
            buffers[slot] = ulong2(e.gpu, e.bytes);
            textures[slot] = ulong2(e.view, e.bytes);
            addresses[slot] = uint4(e.words[0], e.words[1], e.words[2], e.words[3]);
            strides[slot] = e.stride;
            made[slot] = key;
            what = HT_WRITTEN;
        }
    }
    became[slot] = (uchar)what;
    metal::atomic_fetch_add_explicit(counts + what, 1u, metal::memory_order_relaxed);
}
#endif
