// Part of Hayt's ARM64 Metal bridge (bridge-submit.h); included in order by bridge.m.
#pragma once
#include "env-switch.h"
static id<MTLBuffer> hayt_rog_anchor_buf = nil;
static int hayt_hair_order_on(void)
{
    static int v = -1;
    if (v < 0) {
        v = (hayt_env_is_1("HAYT_HAIR_ORDER")) ? 1 : 0;
    }
    return v;
}
static inline id<MTLBuffer> hayt_rog_anchor_get(void)
{
    if (!hayt_hair_order_on() || !device) return nil;
    if (!hayt_rog_anchor_buf) {
        hayt_rog_anchor_buf = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        if (hayt_rog_anchor_buf) make_resident(hayt_rog_anchor_buf);
    }
    return hayt_rog_anchor_buf;
}
#include "draw-runs.h"
#include "pass-ends.h"
#include "icb-draws.h"

// HAYT_METAL_CPU_TIMES: the indirect draw records the GPU has run (Metal 4 command path), and those that drew nothing.
static _Atomic u64 ind_draws_all, ind_draws_empty;

// HAYT_METAL_CPU_TIMES: the draws of the last 5 s, and how many of them could share a draw call. Under submit_lock.
static void draw_runs_note(const u64 *w, u64 words)
{
    static struct draw_runs sum;
    static struct pass_ends ends;
    static u64 since;
    draw_runs_count(w, words, &sum);
    pass_ends_count(w, words, &ends);
    const u64 now = now_ns();
    if (!since) since = now;
    if (now - since < 5000000000ull) return;
    const u64 mesh = sum.mesh_depth + sum.mesh_color + sum.mesh_pixel;
    fprintf(stderr, "hayt_metal: draw runs (5 s, Apple family %d): %llu draws (%llu mesh, %llu indirect), %llu draw calls | joinable as they are %llu"
            " | mesh dispatches that differ from the one before in arguments only %llu: depth-only %llu, with colour %llu, pixel arguments too %llu"
            " | %llu draws left if all were merged\n", gpu_family - 1000, sum.draws, sum.mesh, sum.indirect, sum.records, sum.joinable,
            mesh, sum.mesh_depth, sum.mesh_color, sum.mesh_pixel, sum.draws - sum.joinable - mesh);
    const u64 all = atomic_exchange(&ind_draws_all, 0), empty = atomic_exchange(&ind_draws_empty, 0);
    const u64 *why = ends.why;
    fprintf(stderr, "hayt_metal: pass ends (5 s, Apple family %d): %llu passes, ended by: other targets %llu, the same targets again %llu, compute %llu,"
            " a copy %llu, ray structures %llu, the submission's end %llu, other work %llu | back to the same targets after that work %llu"
            " | split inside by a barrier %llu | indirect draw records %llu, drew nothing %llu (%.1f%%)\n", gpu_family - 1000, ends.passes,
            why[PASS_END_TARGETS], why[PASS_END_SAME], why[PASS_END_COMPUTE], why[PASS_END_COPY], why[PASS_END_RAYS], why[PASS_END_SUBMIT],
            why[PASS_END_OTHER], ends.back, ends.splits, all, empty, all ? 100.0 * (double)empty / (double)all : 0.0);
    const u64 icb_all = atomic_exchange(&icb_records, 0), icb_drew = atomic_exchange(&icb_live, 0);
    if (icb_all) fprintf(stderr, "hayt_metal: indirect command buffers (5 s, Apple family %d): %llu records, of which %llu drew (%.1f%%)\n",
                         gpu_family - 1000, icb_all, icb_drew, 100.0 * (double)icb_drew / (double)icb_all);
    memset(&sum, 0, sizeof(sum));
    memset(&ends, 0, sizeof(ends));
    since = now;
}
#include "mtl4-cmd-state.h"
#include "fg-sun.h"
#include "fg-wires.h"
#if HAYT_HAVE_MTL4
#include "rt-lane.h"
#endif
#include "mtl4-fx.h"
#include "mtl4-cmd-submit.h"
#include "arm64-wine.h"

static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    al_takes(a->waited);
    // Only Metal 4 on this line: without its queue (`mtl4_cmd_init` said why) nothing is submitted.
    return submit_mtl4(a);
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
static NTSTATUS wait_serial(void *p)
{
    return wait_mtl4(p);
}

