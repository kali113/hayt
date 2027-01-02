// Opt-in compute mesh-pull runtime support (HAYT_METAL_MESH_PULL).
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#pragma once

static int pull_one_enc(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HAYT_METAL_PULL_ONE_ENC");
        v = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return v;
}

static int pull_ahead(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HAYT_METAL_MESH_PULL_AHEAD");
        v = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return v;
}

static u64 pull_ring_bytes(void)
{
    static u64 bytes = 0;
    if (!bytes) {
        const char *e = getenv("HAYT_METAL_MESH_PULL_MB");
        long mb = (e && e[0]) ? strtol(e, NULL, 10) : 0;
        if (mb > 0) {
            if (mb < 16) mb = 16;
            if (mb > 2048) mb = 2048;
            bytes = (u64)mb << 20;
        } else if (pull_ahead()) {
            unsigned long long ram = [NSProcessInfo processInfo].physicalMemory;
            bytes = (ram < (20ull << 30)) ? (512ull << 20)
                  : (ram < (30ull << 30)) ? (768ull << 20)
                  : (1024ull << 20);
        } else {
            unsigned long long ram = [NSProcessInfo processInfo].physicalMemory;
            bytes = (ram < (20ull << 30)) ? (384ull << 20) : (512ull << 20);
        }
    }
    return bytes;
}

// Per-draw input to `pull_prep` (24 bytes, matches MSL layout).
struct pull_job {
    uint32_t in_off;         // 0 for direct K_DRAW_MESH; scratch byte offset for clamped K_INDIRECT
    uint32_t direct_groups;  // groups.x for direct K_DRAW_MESH
    uint32_t out_off;        // scratch byte offset of 64-byte output block
    uint32_t stride;         // vertex byte stride (>= 4)
    uint32_t threads;        // threads_x * threads_y * threads_z
    uint32_t _pad;
};

struct pull_params {
    uint32_t count;
    uint32_t slot_base;
    uint32_t slot_end;
    uint32_t _pad;
};

// Paired K_PULL_ARGS record + assigned scratch output offset for one pass.
struct pull_entry {
    const u64 *pa;
    u64 out_off;
};

// Single-thread GPU ring allocator: turns each pass's mesh draws into
// [0..16) record (vat, iat, first, 0),
// [16..32) indirect dispatch (groups, 1, 1, 0),
// [32..52) MTLDrawIndexedPrimitivesIndirectArguments (slots*3, 1, iat/4, 0, 0).
static const char *PULL_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct PullJob {\n"
    "    uint in_off;\n"
    "    uint direct_groups;\n"
    "    uint out_off;\n"
    "    uint stride;\n"
    "    uint threads;\n"
    "    uint _pad;\n"
    "};\n"
    "struct PullParams {\n"
    "    uint count;\n"
    "    uint slot_base;\n"
    "    uint slot_end;\n"
    "    uint _pad;\n"
    "};\n"
    "kernel void pull_prep(device const PullJob *jobs [[buffer(0)]],\n"
    "                      device uint *scratch [[buffer(1)]],\n"
    "                      device uint *stats [[buffer(2)]],\n"
    "                      constant PullParams &p [[buffer(3)]]) {\n"
    "    uint at = p.slot_base;\n"
    "    for (uint idx = 0; idx < p.count; idx++) {\n"
    "        PullJob j = jobs[idx];\n"
    "        uint groups = j.direct_groups;\n"
    "        if (j.in_off != 0u) {\n"
    "            uint in_w = j.in_off / 4u;\n"
    "            uint gy = scratch[in_w + 1u];\n"
    "            uint gz = scratch[in_w + 2u];\n"
    "            groups = (gy == 1u && gz == 1u) ? scratch[in_w] : 0u;\n"
    "        }\n"
    "        ulong slots = ulong(groups) * ulong(j.threads);\n"
    "        ulong first64 = (j.stride >= 4u) ? ((ulong(at) + ulong(j.stride) - 1ul) / ulong(j.stride)) : 0ul;\n"
    "        ulong vat = first64 * ulong(j.stride);\n"
    "        ulong iat = (vat + slots * ulong(j.stride) + 15ul) & ~15ul;\n"
    "        ulong end = (iat + slots * 12ul + 15ul) & ~15ul;\n"
    "        bool ok = (groups > 0u) && (j.threads > 0u) && (j.stride >= 4u)\n"
    "            && (slots <= 0x1ffffffful) && (end <= ulong(p.slot_end)) && (first64 <= 0xfffffffful);\n"
    "        uint base = j.out_off / 4u;\n"
    "        if (ok) {\n"
    "            at = uint(end);\n"
    "            scratch[base + 0u] = uint(vat);\n"
    "            scratch[base + 1u] = uint(iat);\n"
    "            scratch[base + 2u] = uint(first64);\n"
    "            scratch[base + 3u] = 0u;\n"
    "            scratch[base + 4u] = groups;\n"
    "            scratch[base + 5u] = 1u;\n"
    "            scratch[base + 6u] = 1u;\n"
    "            scratch[base + 7u] = 0u;\n"
    "            scratch[base + 8u] = uint(slots * 3ul);\n"
    "            scratch[base + 9u] = 1u;\n"
    "            scratch[base + 10u] = uint(iat / 4ul);\n"
    "            scratch[base + 11u] = 0u;\n"
    "            scratch[base + 12u] = 0u;\n"
    "            scratch[base + 13u] = 0u;\n"
    "            scratch[base + 14u] = 0u;\n"
    "            scratch[base + 15u] = 0u;\n"
    "            stats[2u] += 1u;\n"
    "            stats[3u] += groups;\n"
    "        } else {\n"
    "            for (uint z = 0u; z < 16u; z++) scratch[base + z] = 0u;\n"
    "            if (groups > 0u) stats[1u] += 1u;\n"
    "        }\n"
    "    }\n"
    "    uint used = at - p.slot_base;\n"
    "    if (used > stats[0u]) stats[0u] = used;\n"
    "}\n";

static id<MTLComputePipelineState> pull_prep_pipeline(void)
{
    static id<MTLComputePipelineState> pso = nil;
    static int tried = 0;
    if (tried) return pso;
    tried = 1;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:PULL_SOURCE]
                                              options:nil
                                                error:&err];
    if (!lib) {
        fprintf(stderr, "hayt_metal: mesh-pull library failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"pull_prep"];
    if (!fn) return nil;
    pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "hayt_metal: mesh-pull pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return pso;
}

// Ring state is accessed only under `submit_lock`.
static id<MTLBuffer> pull_ring_buf = nil;
// [0..16): GPU stats (peak_used, dropped, draws, groups);
// [64..72): constant uint64_t pull_ring_buf.gpuAddress for vertex-pull stage (cache-line isolated).
static id<MTLBuffer> pull_head_buf = nil;
static id<MTLFence> pull_fences[2] = {nil, nil};
static int pull_fence_armed[2] = {0, 0};
static int pull_slot_next = 0;
static u64 pull_last_report_ns = 0;

static int pull_ring_ready(void)
{
    if (pull_ring_buf && pull_head_buf && pull_fences[0] && pull_fences[1]) return 1;
    static int failed = 0;
    if (failed) return 0;
    u64 bytes = pull_ring_bytes();
    pull_ring_buf = [device newBufferWithLength:(NSUInteger)bytes
                                        options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    pull_head_buf = [device newBufferWithLength:256
                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    pull_fences[0] = [device newFence];
    pull_fences[1] = [device newFence];
    if (!pull_ring_buf || !pull_head_buf || !pull_fences[0] || !pull_fences[1]) {
        fprintf(stderr, "hayt_metal: HAYT_METAL_MESH_PULL ring allocation failed (%llu MiB)\n",
                (unsigned long long)(bytes >> 20));
        pull_ring_buf = nil;
        pull_head_buf = nil;
        pull_fences[0] = nil;
        pull_fences[1] = nil;
        failed = 1;
        return 0;
    }
    memset(pull_head_buf.contents, 0, 256);
    uint64_t ring_gpu = pull_ring_buf.gpuAddress;
    memcpy((uint8_t *)pull_head_buf.contents + 64, &ring_gpu, sizeof(ring_gpu));
    make_resident(pull_ring_buf);
    make_resident(pull_head_buf);
    pull_last_report_ns = now_ns();
    fprintf(stderr, "hayt_metal: HAYT_METAL_MESH_PULL ring=%llu MiB ahead=%d one_enc=%d\n",
            (unsigned long long)(bytes >> 20), pull_ahead(), pull_one_enc());
    return 1;
}

static void pull_report(void)
{
    if (!pull_head_buf) return;
    u64 now = now_ns();
    if (now - pull_last_report_ns < 5000000000ull) return;
    pull_last_report_ns = now;
    volatile uint32_t *st = (volatile uint32_t *)pull_head_buf.contents;
    uint32_t peak = st[0], dropped = st[1], draws = st[2], groups = st[3];
    st[0] = 0; st[1] = 0; st[2] = 0; st[3] = 0;
    if (draws > 0 || dropped > 0) {
        u64 slot_bytes = pull_ahead() ? (pull_ring_buf.length / 2) : pull_ring_buf.length;
        fprintf(stderr, "hayt_metal: mesh-pull (5 s): draws=%u groups=%u peak=%.1f/%llu MiB dropped=%u\n",
                draws, groups, (double)peak / 1048576.0,
                (unsigned long long)(slot_bytes >> 20), dropped);
    }
}

static inline void pull_patch_args(uint8_t *dst, const void *src, u64 len,
                                   u64 rec_at, u64 rec_gpu, u64 ring_at, u64 ring_gpu)
{
    memcpy(dst, src, (size_t)len);
    if (rec_at + 8 <= len) memcpy(dst + rec_at, &rec_gpu, 8);
    if (ring_at + 8 <= len) memcpy(dst + ring_at, &ring_gpu, 8);
}
