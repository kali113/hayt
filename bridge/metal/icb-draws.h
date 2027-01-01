// Indirect draws through Metal indirect command buffers, on Apple family 9 and newer (M3 on).
//
// ExecuteIndirect of up to N records is N indirect draws in the loop of bridge-submit.h and mtl4-cmd-submit.h, also when
// the count buffer or the records themselves leave most of them empty: each empty one is still encoded by the CPU and
// walked by the GPU. Here a compute program reads the records that the clamp program left (clamp-source.h: bounded, and
// empty past the count), writes one command for each that draws, in their order and without gaps, and how many there
// are. The pass then holds one executeCommandsInBuffer whose range the GPU fills in.
//
// A command carries the draw only. Pipeline, buffers, raster, depth and stencil state, viewports and blend colour are
// the encoder's own (inherited). What cannot come along keeps the loop: geometry draws (each record is bound as an
// argument), rectangle lists (rewritten after this program has run), passes spread over layers (lamp-grid.h: a layer
// per draw), draws under an occlusion query or the depth bounds test, and pipelines with no second form
// (icb-pipelines.h).
//
// Elsewhere such buffers lost to plain indirect draws once more than 25 to 42 % of the records drew. So the share that
// drew is read back once the GPU is done, and a draw above ICB_DENSE_PERCENT takes the loop, but for one in ICB_AGAIN,
// which looks again. Not measured in Hayt yet, on any family.
//
// The first part is plain C, checked by tools/tests/icb-plan.sh; tools/tests/icb-draws.sh compares pictures.
#pragma once
enum { ICB_LEAST = 16, ICB_MOST = 16384, ICB_DENSE_PERCENT = 40, ICB_AGAIN = 64 };

// One indirect draw for the compute program. Its first two words are Metal's MTLIndirectCommandBufferExecutionRange.
struct icb_job {
    uint32_t base, live, records, kind; // live: written by the GPU
    u64 commands, from, indices_at;     // the command buffer's resource ID; addresses of the clamped records and the indices
    uint32_t primitive, wide, indices, mesh[3];
};
_Static_assert(sizeof(struct icb_job) == 64, "icb_job must match MSL IcbJob (64 bytes)");

// What the submission's indirect draws became, one for each K_INDIRECT. `pipe` is 0 where the loop draws.
struct icb_draw { u64 pipe, job; void *with; uint32_t records, key; int mesh; };

// Whether a K_INDIRECT of these operands may run from an indirect command buffer (`least` records or more).
static inline int icb_fits(const u64 *o, u64 least)
{
    return (o[0] == 0 || (o[0] == 1 && o[10]) || o[0] == 3) && o[1] && o[4] >= least && o[4] <= ICB_MOST;
}

// Notes what a submission needs while its budgets are counted: commands for [0] plain and [1] mesh draws, and draws.
struct icb_need { u64 commands[2], draws; int rects; };
static inline void icb_need_step(struct icb_need *n, u64 kind, u64 len, const u64 *o, u64 least)
{
    if (kind == K_EXPAND_RECTS_INDIRECT) n->rects = 1;
    if (kind != K_INDIRECT || len != 17 || o[0] == 2) return;
    if (!n->rects && icb_fits(o, least)) {
        n->commands[o[0] == 3] += o[4];
        n->draws++;
    }
    n->rects = 0;
}

// The share of a draw's records that drew when it last ran this way, and how often it took the loop since.
struct icb_seen { _Atomic uint32_t percent, loops; };
static struct icb_seen icb_seen[1024];

static inline uint32_t icb_key(u64 pipe, u64 records) { return (uint32_t)(((pipe >> 4) ^ records * 0x9e3779b1u) * 0x9e3779b97f4a7c15ull >> 54); }
static inline int icb_worth(uint32_t key)
{
    if (atomic_load_explicit(&icb_seen[key].percent, memory_order_relaxed) <= ICB_DENSE_PERCENT) return 1;
    return atomic_fetch_add_explicit(&icb_seen[key].loops, 1, memory_order_relaxed) % ICB_AGAIN == ICB_AGAIN - 1;
}
static inline void icb_saw(uint32_t key, u64 live, u64 records)
{
    if (records && live <= records) atomic_store_explicit(&icb_seen[key].percent, (uint32_t)(live * 100 / records), memory_order_relaxed);
}

static const char *ICB_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct IcbJob {\n"
    "    uint base, live, records, kind;\n"
    "    command_buffer commands;\n"
    "    ulong from, indices_at;\n"
    "    uint primitive, wide, indices;\n"
    "    packed_uint3 mesh;\n"
    "};\n"
    "static primitive_type shape(uint p) {\n"
    "    switch (p) {\n"
    "    case 0: return primitive_type::point;\n"
    "    case 1: return primitive_type::line;\n"
    "    case 2: return primitive_type::line_strip;\n"
    "    case 4: return primitive_type::triangle_strip;\n"
    "    default: return primitive_type::triangle;\n"
    "    }\n"
    "}\n"
    "kernel void icb_draws(device IcbJob *jobs [[buffer(0)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                      uint lane [[thread_index_in_threadgroup]]) {\n"
    "    device IcbJob &j = jobs[tg];\n"
    "    device const uint *records = (device const uint *)j.from;\n"
    "    const uint count = j.records, base = j.base;\n"
    "    threadgroup uint draws[64];\n"
    "    uint live = 0;\n"
    "    for (uint tile = 0; tile < (count + 63) / 64; tile++) {\n"
    "        const uint record = tile * 64 + lane;\n"
    "        device const uint *d = records + record * 5;\n"
    "        uint n = 0;\n"
    "        if (record < count) {\n"
    "#ifdef ICB_MESH\n"
    "            n = d[0] && d[1] && d[2] ? 1u : 0u;\n"
    "#else\n"
    "            n = d[0] && d[1] ? d[0] : 0u;\n"
    // The loop's draws are told the index buffer's length and read 0 past it. A command is not: its count is cut there.
    "            if (j.kind == 1u) n = d[2] < j.indices ? min(n, j.indices - d[2]) : 0u;\n"
    "#endif\n"
    "        }\n"
    "        draws[lane] = n ? 1u : 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint before = 0, all = 0;\n"
    "        for (uint i = 0; i < 64; i++) { if (i < lane) before += draws[i]; all += draws[i]; }\n"
    "        if (n) {\n"
    "            render_command c(j.commands, base + live + before);\n"
    "            c.reset();\n"
    "#ifdef ICB_MESH\n"
    "            c.draw_mesh_threadgroups(uint3(d[0], d[1], d[2]), uint3(1), uint3(j.mesh));\n"
    "#else\n"
    "            if (j.kind == 0u) c.draw_primitives(shape(j.primitive), d[2], n, d[1], d[3]);\n"
    "            else if (j.wide) c.draw_indexed_primitives(shape(j.primitive), n, (device const uint *)j.indices_at + d[2], d[1], d[3], d[4]);\n"
    "            else c.draw_indexed_primitives(shape(j.primitive), n, (device const ushort *)j.indices_at + d[2], d[1], d[3], d[4]);\n"
    "#endif\n"
    "        }\n"
    "        live += all;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lane == 0) j.live = live;\n"
    "}\n";

#ifdef __OBJC__
static id<MTLComputePipelineState> icb_program(int mesh)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (int m = 0; m < 2; m++) {
            NSError *e = nil;
            MTLCompileOptions *co = [MTLCompileOptions new];
            if (m) co.preprocessorMacros = @{ @"ICB_MESH": @1 };
            id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:ICB_SOURCE] options:co error:&e];
            id<MTLFunction> f = [l newFunctionWithName:@"icb_draws"];
            made[m] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[m]) fprintf(stderr, "hayt_metal: the indirect command program (%s) did not build, the loop draws: %s\n",
                                  m ? "mesh" : "plain", e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[mesh];
}

// Command buffers of plain [0] and mesh [1] draws, taken again once the submission that used one is done. Under
// submit_lock. If all are in use the loop draws.
enum { ICB_POOL = 12 };
static struct { __strong id<MTLIndirectCommandBuffer> commands; u64 serial, room; } icb_pool[2][ICB_POOL];

static int icb_take(int mesh, u64 want, u64 done_serial)
{
    int free_slot = -1;
    for (int i = 0; i < ICB_POOL; i++) {
        if (icb_pool[mesh][i].serial > done_serial) continue;
        if (icb_pool[mesh][i].commands && icb_pool[mesh][i].room >= want) return i;
        if (free_slot < 0 || !icb_pool[mesh][i].commands) free_slot = i;
    }
    if (free_slot < 0) return -1;
    u64 room = 1024;
    while (room < want) room *= 2;
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = mesh ? MTLIndirectCommandTypeDrawMeshThreadgroups : MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    d.inheritPipelineState = YES;
    d.inheritBuffers = YES;
    d.maxVertexBufferBindCount = 0;
    d.maxFragmentBufferBindCount = 0;
    if (mesh) {
        d.maxObjectBufferBindCount = 0;
        d.maxMeshBufferBindCount = 0;
    } else {
        d.supportDynamicAttributeStride = YES; // vertex layouts take their stride from the encoder (bridge-pipelines.h)
    }
    id<MTLIndirectCommandBuffer> made = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:(NSUInteger)room
        options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!made) return -1;
    if (icb_pool[mesh][free_slot].commands) {
        unresident(icb_pool[mesh][free_slot].commands);
        hold_until_handled(icb_pool[mesh][free_slot].commands);
    }
    icb_pool[mesh][free_slot].commands = made;
    icb_pool[mesh][free_slot].room = room;
    make_resident(made);
    return free_slot;
}

// A submission's use of them.
struct icb_sub {
    struct icb_draw *draw; // one for each K_INDIRECT, or NULL: the loop draws everything
    u64 count, planned, want[2], used[2], done_serial;
    int slot[2];           // -1: none yet, -2: none to have
};

static void icb_begin(struct icb_sub *s, const struct icb_need *need, u64 indirect, u64 done_serial)
{
    memset(s, 0, sizeof *s);
    s->slot[0] = s->slot[1] = -1;
    if (!need->draws) return;
    s->draw = calloc((size_t)indirect, sizeof *s->draw);
    s->count = indirect;
    s->done_serial = done_serial;
    for (int m = 0; m < 2; m++) s->want[m] = need->commands[m] < ICB_MOST ? need->commands[m] : ICB_MOST;
}

// The serial of the submission, or 0 if the GPU got none of it.
static void icb_end(struct icb_sub *s, u64 serial)
{
    for (int m = 0; m < 2; m++) if (s->slot[m] >= 0) icb_pool[m][s->slot[m]].serial = serial;
    free(s->draw);
    s->draw = NULL;
}

// HAYT_METAL_CPU_TIMES: records of the draws that ran this way, and those of them that drew.
static _Atomic u64 icb_records, icb_live;

// For when the GPU is done with a submission: reads how many commands each of its draws had. nil if there is none.
static void (^icb_reader(const struct icb_sub *s, id<MTLBuffer> scratch))(void)
{
    if (!s->draw || !s->planned) return nil;
    NSData *kept = [NSData dataWithBytes:s->draw length:(NSUInteger)s->count * sizeof *s->draw];
    return [^{
        const struct icb_draw *d = kept.bytes;
        for (NSUInteger i = 0; i < kept.length / sizeof *d; i++) {
            if (!d[i].pipe) continue;
            const u64 live = ((const struct icb_job *)((const uint8_t *)scratch.contents + d[i].job))->live;
            icb_saw(d[i].key, live, d[i].records);
            atomic_fetch_add_explicit(&icb_records, d[i].records, memory_order_relaxed);
            atomic_fetch_add_explicit(&icb_live, live, memory_order_relaxed);
        }
    } copy];
}

// Plans the indirect draws of words `from` to `to` that are clamped and fit (`one_pass`: up to the pass's end), the first
// of them the submission's `k`th: their jobs go into `scratch`, mesh jobs behind plain ones. `jobs[m]` and `at[m]` say how
// many and where.
static void icb_plan(struct icb_sub *s, const u64 *w, u64 from, u64 to, int one_pass, u64 k, const u64 *clamped_at,
                     id<MTLBuffer> scratch, u64 *scratch_used, u64 jobs[2], u64 at[2])
{
    jobs[0] = jobs[1] = 0;
    if (!s->draw) return;
    const u64 least = icb_mode() == ICB_ALL ? 1 : ICB_LEAST, first = k;
    for (int m = 0; m < 2; m++) {
        at[m] = *scratch_used;
        if (!s->want[m] || !icb_program(m)) continue;
        u64 pipe = 0;
        int rects = 0;
        k = first;
        for (u64 i = from; i < to;) {
            const u64 kind = w[i] & 0xffff, len = (w[i] >> 16) & 0xffff, *o = w + i + 1;
            if (!len || len > to - i) break;
            i += len;
            if (kind == K_PASS || kind == K_END_PASS) {
                if (one_pass) break;
                pipe = 0;
            } else if (kind == K_RENDER_PIPELINE && len == 3) {
                pipe = o[0];
            } else if (kind == K_EXPAND_RECTS_INDIRECT) {
                rects = 1;
            } else if (kind == K_INDIRECT && len == 17) {
                const u64 mine = k++;
                if (o[0] == 2) continue;
                const int skip = rects;
                rects = 0;
                if (skip || (o[0] == 3) != m || !pipe || mine >= s->count || s->draw[mine].pipe || !clamped_at[mine] || !icb_fits(o, least)) continue;
                const uint32_t key = icb_key(pipe, o[4]);
                if (icb_mode() != ICB_ALL && !icb_worth(key)) continue;
                id<MTLRenderPipelineState> with = icb_variant(pipe);
                if (!with || s->used[m] + o[4] > s->want[m] || *scratch_used + sizeof(struct icb_job) > scratch.length) continue;
                if (s->slot[m] == -1) {
                    const int slot = icb_take(m, s->want[m], s->done_serial);
                    s->slot[m] = slot < 0 ? -2 : slot;
                    if (slot >= 0) icb_pool[m][slot].serial = ~0ull; // until icb_end
                }
                if (s->slot[m] < 0) break;
                struct icb_job job = {
                    .base = (uint32_t)s->used[m], .records = (uint32_t)o[4], .kind = (uint32_t)o[0],
                    .commands = icb_pool[m][s->slot[m]].commands.gpuResourceID._impl, .from = scratch.gpuAddress + clamped_at[mine],
                    .primitive = m ? 0 : (uint32_t)o[8],
                };
                if (m) for (int q = 0; q < 3; q++) job.mesh[q] = (uint32_t)o[8 + q];
                if (o[0] == 1) {
                    __unsafe_unretained id<MTLBuffer> ib = OBJ(o[10]);
                    const u64 left = o[11] < ib.length ? (ib.length - o[11]) / (o[9] ? 4 : 2) : 0;
                    job.wide = o[9] != 0;
                    job.indices = (uint32_t)(left < 0xffffffffull ? left : 0xffffffffull);
                    job.indices_at = ib.gpuAddress + o[11];
                }
                memcpy((uint8_t *)scratch.contents + *scratch_used, &job, sizeof job);
                s->draw[mine] = (struct icb_draw){ pipe, *scratch_used, (__bridge void *)with, (uint32_t)o[4], key, m };
                *scratch_used += sizeof job;
                s->used[m] += o[4];
                s->planned++;
                jobs[m]++;
            }
        }
    }
}

// The draw to run in place of the loop for the `k`th K_INDIRECT with pipeline `pipe` bound, or NULL.
static inline const struct icb_draw *icb_ready(const struct icb_sub *s, u64 k, u64 pipe)
{
    return s->draw && k < s->count && s->draw[k].pipe && s->draw[k].pipe == pipe ? &s->draw[k] : NULL;
}
#endif
