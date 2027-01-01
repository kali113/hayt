#pragma once

// Native Metal occlusion query support (HAYT_METAL_OCCLUSION=1).
//
// Stream opcodes (matching crates/hayt-gpu/src/metal/stream.rs):
//   K_QUERY_BEGIN   = 47: [heap_buf_handle, query_index]            (len = 3)
//   K_QUERY_END     = 48: [heap_buf_handle, query_index]            (len = 3)
//   K_QUERY_RESOLVE = 49: [heap_buf_handle, kind, first, count,
//                          dst_buf_handle, dst_offset]              (len = 7)
//
// Within a render pass, queries write hardware sample counts into a
// per-submission private scratch buffer (`visibilityResultBuffer`). When the
// pass ends (or splits across encoders), `occ_accumulate_batch` adds or stores
// each recorded slot into its destination query-heap Metal buffer.

#define OCC_SCRATCH_SLOTS 8192u
#define OCC_SCRATCH_BYTES (OCC_SCRATCH_SLOTS * 8u)
#define OCC_BATCH_MAX 1024u

struct occ_rec {
    uint64_t heap_addr;
    uint32_t slot;
    uint32_t index;
    uint32_t accum;
    uint32_t pad;
};

struct occ_state {
    id<MTLBuffer> scratch;
    id<MTLBuffer> cur_heap;
    uint32_t cur_slot;
    uint32_t cur_idx;
    uint32_t cur_accum;
    int active;
    int pending_resume;
    id<MTLBuffer> resume_heap;
    uint32_t resume_idx;
    uint32_t next_slot;
    uint32_t count;
    struct occ_rec recs[OCC_BATCH_MAX];
};

static NSString *const OCC_SHADER_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct OccRec {\n"
    "    ulong heap_addr;\n"
    "    uint slot;\n"
    "    uint index;\n"
    "    uint accum;\n"
    "    uint pad;\n"
    "};\n"
    "kernel void occ_accumulate_batch(\n"
    "    device const ulong *scratch [[buffer(0)]],\n"
    "    device const OccRec *recs [[buffer(1)]],\n"
    "    constant uint &count [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= count) return;\n"
    "    OccRec r = recs[gid];\n"
    "    device ulong *dst = (device ulong *)r.heap_addr;\n"
    "    ulong v = scratch[r.slot];\n"
    "    if (r.accum) dst[r.index] += v;\n"
    "    else dst[r.index] = v;\n"
    "}\n"
    "kernel void occ_resolve_binary(\n"
    "    device const ulong *src [[buffer(0)]],\n"
    "    device ulong *dst [[buffer(1)]],\n"
    "    constant uint2 &range [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= range.y) return;\n"
    "    dst[gid] = src[range.x + gid] ? 1ull : 0ull;\n"
    "}\n";

static id<MTLComputePipelineState> occ_accum_pso;
static id<MTLComputePipelineState> occ_binary_pso;

static void occ_ensure_pipelines(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:OCC_SHADER_SOURCE options:nil error:&e];
        if (!lib) {
            fprintf(stderr, "hayt_metal: occlusion query shader compile failed: %s\n",
                    e ? e.localizedDescription.UTF8String : "unknown");
            return;
        }
        id<MTLFunction> f_acc = [lib newFunctionWithName:@"occ_accumulate_batch"];
        id<MTLFunction> f_bin = [lib newFunctionWithName:@"occ_resolve_binary"];
        if (f_acc) occ_accum_pso = [device newComputePipelineStateWithFunction:f_acc error:&e];
        if (f_bin) occ_binary_pso = [device newComputePipelineStateWithFunction:f_bin error:&e];
        if (!occ_accum_pso || !occ_binary_pso) {
            fprintf(stderr, "hayt_metal: occlusion query PSO failed: %s\n",
                    e ? e.localizedDescription.UTF8String : "unknown");
        }
    });
}

static inline int occ_pass_has_queries(const u64 *w, u64 from, u64 words)
{
    for (u64 i = from; i < words;) {
        u64 h = w[i];
        u64 k = h & 0xffff, l = (h >> 16) & 0xffff;
        if (!l || l > words - i || k == K_END_PASS || k == K_PASS) break;
        if (k == K_QUERY_BEGIN || k == K_QUERY_END) return 1;
        i += l;
    }
    return 0;
}

static id<MTLBuffer> occ_scratch_pool[4];
static _Atomic uint32_t occ_scratch_ring;
static os_unfair_lock occ_pool_lock = OS_UNFAIR_LOCK_INIT;

static inline void occ_attach_scratch(struct occ_state *st, id pass_desc, NSMutableArray **cb_retain)
{
    (void)cb_retain;
    if (!st->scratch) {
        uint32_t slot = atomic_fetch_add_explicit(&occ_scratch_ring, 1, memory_order_relaxed) & 3u;
        os_unfair_lock_lock(&occ_pool_lock);
        if (!occ_scratch_pool[slot]) {
            id<MTLBuffer> b = [device newBufferWithLength:OCC_SCRATCH_BYTES options:MTLResourceStorageModePrivate];
            if (b) {
                make_resident(b);
                occ_scratch_pool[slot] = b;
            }
        }
        st->scratch = occ_scratch_pool[slot];
        os_unfair_lock_unlock(&occ_pool_lock);
        if (!st->scratch) return;
    }
    [pass_desc setVisibilityResultBuffer:st->scratch];
}

static inline void occ_record_end(struct occ_state *st, int for_split)
{
    if (!st->active) return;
    if (st->cur_heap) {
        // The accumulate kernel takes a batch's records side by side, so one result is one record: a query begun
        // and ended again (in a pass, or in passes made one) takes the earlier one's place, as the last one counts.
        const uint64_t heap = st->cur_heap.gpuAddress;
        uint32_t at = st->count;
        if (!st->cur_accum)
            for (uint32_t i = 0; i < st->count; i++)
                if (st->recs[i].index == st->cur_idx && st->recs[i].heap_addr == heap) { at = i; break; }
        if (at < OCC_BATCH_MAX) {
            st->recs[at] = (struct occ_rec){ .heap_addr = heap, .slot = st->cur_slot, .index = st->cur_idx, .accum = st->cur_accum };
            if (at == st->count) st->count++;
        }
    }
    if (for_split) {
        st->pending_resume = 1;
        st->resume_heap = st->cur_heap;
        st->resume_idx = st->cur_idx;
    }
    st->active = 0;
    st->cur_heap = nil;
}

static inline int occ_begin(struct occ_state *st, id<MTLBuffer> heap, uint32_t index, int is_continuation, uint32_t *out_slot)
{
    if (!st->scratch || !heap) return 0;
    if (st->active) occ_record_end(st, 0);
    if (st->next_slot >= OCC_SCRATCH_SLOTS) return 0;
    uint32_t slot = st->next_slot++;
    st->active = 1;
    st->cur_heap = heap;
    st->cur_slot = slot;
    st->cur_idx = index;
    st->cur_accum = is_continuation ? 1u : 0u;
    *out_slot = slot;
    return 1;
}
